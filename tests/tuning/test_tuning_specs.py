# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from pathlib import Path

from pydantic import ValidationError

import hypothesis.strategies as st
from hypothesis import given
from pytest import raises

from lenskit.schemas.tuning import MetricConfig, SearchConfig, SearchParam, TuningSpec


def test_merge_configs():
    first = SearchConfig(max_epochs=42)
    second = SearchConfig(min_epochs=17)
    both = first.merge(second)
    assert both.max_epochs == 42
    assert both.min_epochs == 17


def test_require_range():
    with raises(TypeError):
        SearchParam(type="int")
    with raises(TypeError):
        SearchParam(type="int", min=0)
    with raises(TypeError):
        SearchParam(type="int", max=0)


def test_bool_accepts_no_range():
    spec = SearchParam(type="bool")
    assert spec.type == "bool"


def test_pow2_must_be_int():
    with raises(ValueError):
        SearchParam(type="float", min=2, max=10, scale="pow2")


def test_require_choices():
    with raises(ValueError):
        SearchParam(type="choice")


def test_metric_name():
    search = SearchConfig(metric="RBP")
    assert search.metric == "RBP"


def test_metric_table_options():
    search = SearchConfig.model_validate({"metric": {"name": "RBP", "patience": 0.5}})
    assert isinstance(search.metric, MetricConfig)
    assert search.metric.name == "RBP"
    assert search.metric.options == {"patience": 0.5}


def test_metric_table_requires_name():
    with raises(ValidationError):
        SearchConfig.model_validate({"metric": {"patience": 0.5}})


def test_metric_table_rejects_table_options():
    # nested tables are reserved for configuring objects such as rank weights
    with raises(ValidationError, match="table-valued"):
        SearchConfig.model_validate(
            {"metric": {"name": "NDCG", "weight": {"name": "LogRankWeight"}}}
        )


def test_load_metric_table(tmp_path: Path):
    spec_file = tmp_path / "search.toml"
    spec_file.write_text(
        """
[search]
metric = { name = "RBP", patience = 0.5 }

[space.scorer]
damping = { type = "float", min = 0, max = 10 }

[pipeline]
file = "pipeline.toml"
"""
    )
    spec = TuningSpec.load(spec_file)
    assert spec.search.metric == MetricConfig.model_validate({"name": "RBP", "patience": 0.5})


@given(
    st.dictionaries(
        st.from_regex(r"[a-z_]+", fullmatch=True).filter(lambda k: k != "name"),
        # JSON has no NaN or infinity
        st.none()
        | st.booleans()
        | st.integers()
        | st.floats(allow_nan=False, allow_infinity=False)
        | st.text(),
    )
)
def test_metric_table_round_trips(options):
    # the spec is saved to config.json, so its metric options must survive JSON
    search = SearchConfig.model_validate({"metric": {"name": "RBP"} | options})
    copy = SearchConfig.model_validate_json(search.model_dump_json())
    assert isinstance(copy.metric, MetricConfig)
    assert copy.metric.options == options


def test_direction_minimizes_rmse():
    assert SearchConfig(metric="RMSE").resolved_direction() == "min"


def test_direction_minimizes_rmse_table():
    search = SearchConfig.model_validate({"metric": {"name": "RMSE"}})
    assert search.resolved_direction() == "min"


def test_direction_minimizes_rmse_path():
    # the direction comes from the metric class, not from its name
    assert SearchConfig(metric="lenskit.metrics:RMSE").resolved_direction() == "min"


def test_direction_maximizes_rbp():
    assert SearchConfig(metric="RBP").resolved_direction() == "max"


def test_direction_override():
    search = SearchConfig(metric="RBP", direction="min")
    assert search.resolved_direction() == "min"


def test_merge_new_metric_drops_default_direction():
    # the defaults minimize RMSE; that must not carry over to the spec's RBP
    defaults = SearchConfig(metric="RMSE", direction="min")
    merged = defaults.merge(SearchConfig(metric="RBP"))
    assert merged.resolved_direction() == "max"


def test_merge_keeps_default_direction():
    defaults = SearchConfig(metric="RBP", direction="min")
    merged = defaults.merge(SearchConfig(max_points=10))
    assert merged.resolved_direction() == "min"


def test_merge_string_metric_replaces_table():
    defaults = SearchConfig.model_validate({"metric": {"name": "RBP", "patience": 0.5}})
    merged = defaults.merge(SearchConfig(metric="NDCG"))
    assert merged.metric == "NDCG"


def test_merge_table_metric_replaces_table():
    # options from the defaults' metric must not leak into the spec's metric
    defaults = SearchConfig.model_validate({"metric": {"name": "RBP", "patience": 0.5}})
    spec = SearchConfig.model_validate({"metric": {"name": "NDCG", "n": 5}})
    merged = defaults.merge(spec)
    assert merged.metric == MetricConfig.model_validate({"name": "NDCG", "n": 5})


def test_merge_keeps_default_metric():
    defaults = SearchConfig.model_validate({"metric": {"name": "RBP", "patience": 0.5}})
    merged = defaults.merge(SearchConfig(max_points=10))
    assert merged.metric == MetricConfig.model_validate({"name": "RBP", "patience": 0.5})
