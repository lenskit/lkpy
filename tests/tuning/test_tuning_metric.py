# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from pathlib import Path

import numpy as np

from pytest import approx, raises

from lenskit.basic import PopScorer
from lenskit.batch import recommend
from lenskit.data import Dataset
from lenskit.metrics import NDCG, RBP, MeasurementCollector
from lenskit.pipeline import topn_pipeline
from lenskit.schemas.tuning import MetricConfig, SearchConfig, TuningSpec
from lenskit.splitting import simple_test_pair
from lenskit.tuning._measure import (
    _with_metric,
    measure_pipeline,
    metric_label,
    objective_metric,
)


def search_metric(metric: str | dict) -> SearchConfig:
    return SearchConfig.model_validate({"metric": metric})


def test_metric_from_name():
    metric = objective_metric(search_metric("RBP"))
    assert isinstance(metric, RBP)


def test_metric_from_name_with_length():
    # NDCG@10 is one of the tuner's default metric labels, so it must keep working
    metric = objective_metric(search_metric("NDCG@10"))
    assert isinstance(metric, NDCG)
    assert metric.n == 10


def test_metric_from_table():
    metric = objective_metric(search_metric({"name": "RBP", "patience": 0.5}))
    assert isinstance(metric, RBP)
    assert metric.patience == 0.5


def test_metric_from_path():
    metric = objective_metric(search_metric("lenskit.metrics:RBP"))
    assert isinstance(metric, RBP)


def test_no_metric():
    assert objective_metric(SearchConfig()) is None


def test_unknown_metric():
    with raises(ValueError, match="unknown metric"):
        objective_metric(search_metric("NotAMetric"))


def test_non_metric_class():
    with raises(TypeError, match="not a metric"):
        objective_metric(search_metric("GeometricRankWeight"))


def test_unimportable_metric():
    with raises(ValueError, match="cannot import"):
        objective_metric(search_metric("lenskit.metrics:NotAMetric"))


def test_invalid_metric_option():
    with raises(ValueError, match="invalid options"):
        objective_metric(search_metric({"name": "RBP", "bogus": 1}))


def test_length_on_prediction_metric():
    # RMSE has no list length, so RMSE@5 must fail with a clear message
    with raises(ValueError, match="invalid options"):
        objective_metric(search_metric("RMSE@5"))


def test_metric_without_mean():
    # UniqueItemCount counts items across all lists, so there is no per-list mean
    with raises(TypeError, match="per-list mean"):
        objective_metric(search_metric("UniqueItemCount"))


def test_metric_without_direction():
    # longer lists are neither better nor worse, so ListLength declares no direction
    with raises(ValueError, match="optimization direction"):
        objective_metric(search_metric("ListLength"))


def test_label_from_table():
    assert metric_label(search_metric({"name": "NDCG", "n": 5})) == "NDCG@5"


def test_with_metric_replaces_same_label():
    # RBP(patience=0.5) has the same label as the default RBP()
    objective = RBP(patience=0.5)
    metrics = _with_metric([RBP(), NDCG()], objective)
    assert [m.label for m in metrics] == ["NDCG", "RBP"]
    assert metrics[-1] is objective


def test_measure_replaces_default_with_same_label(ml_ds: Dataset):
    # RBP(patience=0.5) has the same label as the default RBP(), so its value
    # must replace the default's rather than collide with it
    spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
    spec.search.metric = MetricConfig.model_validate({"name": "RBP", "patience": 0.5})

    # a small sample of users keeps this test fast
    split = simple_test_pair(ml_ds, n_users=50, rng=np.random.default_rng(42))
    pipe = topn_pipeline(PopScorer())
    pipe.train(split.train)

    results = measure_pipeline(spec, pipe, split.test)

    expected = MeasurementCollector()
    expected.add_metric(RBP(patience=0.5))
    for key, recs in recommend(pipe, split.test, n=spec.search.list_length):
        truth = split.test.lookup(key)
        assert truth is not None
        expected.add_list_measurement(recs, truth)

    assert results["RBP"] == approx(expected.summary_metrics()["RBP.mean"])
