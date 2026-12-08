# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from os import fspath
from pathlib import Path

from click.testing import CliRunner

from pytest import MonkeyPatch, importorskip

from lenskit.cli import lenskit
from lenskit.config import LenskitSettings, reconfigure

# Every metric below differs from the others and from the RBP fallback, so each test's
# expected metric shows which source won and the fallback can't make a test pass by accident.

# sets `metric = "RMSE"` in its [search] table
SPEC_WITH_METRIC = Path("pipelines/bias-search.toml")

# a bias search with no [search] table, so the spec sets no metric
SPEC_WITHOUT_METRIC = """
[space.scorer]
damping.user = { type = "float", min = 0.1, max = 100, scale = "log" }

[pipeline.meta]
name = "bias"

[pipeline.options]
base = "std:topn-predict"

[pipeline.components.scorer]
class = "lenskit.basic.BiasScorer"
"""

# global tuning defaults that name RecipRank
SETTINGS_WITH_METRIC = {"tuning": {"defaults": {"metric": "RecipRank"}}}

# the tests pass `--metric NDCG` when they test the command-line option


class StopBeforeTraining(Exception):
    pass


def tuned_metric(
    monkeypatch: MonkeyPatch, out: Path, spec: Path, *args: str, settings: dict | None = None
) -> str | None:
    """
    Run ``lenskit tune``, stopping before it loads data or trains, and return the tuner's metric.
    """
    importorskip("optuna")
    from lenskit import tuning

    seen = {}

    class SetupOnlyTuner(tuning.PipelineTuner):
        def set_data(self, *_args, **_kwargs):
            seen["metric"] = self.spec.search.metric
            raise StopBeforeTraining()

    monkeypatch.setattr(tuning, "PipelineTuner", SetupOnlyTuner)

    cli_args = ["tune", "-T", "unused", "-V", "unused", *args, fspath(spec), fspath(out)]
    # ignore any local LensKit config
    with reconfigure(LenskitSettings.model_validate(settings or {})):
        result = CliRunner().invoke(lenskit, cli_args)

    assert isinstance(result.exception, StopBeforeTraining), result.output
    return seen["metric"]


def write_spec_without_metric(tmp_path: Path) -> Path:
    spec = tmp_path / "search.toml"
    spec.write_text(SPEC_WITHOUT_METRIC)
    return spec


def test_tune_uses_spec_metric(monkeypatch: MonkeyPatch, tmp_path: Path):
    metric = tuned_metric(monkeypatch, tmp_path / "out", SPEC_WITH_METRIC)
    assert metric == "RMSE"


def test_tune_metric_option_overrides_spec(monkeypatch: MonkeyPatch, tmp_path: Path):
    metric = tuned_metric(monkeypatch, tmp_path / "out", SPEC_WITH_METRIC, "--metric", "NDCG")
    assert metric == "NDCG"


def test_tune_uses_default_metric_from_settings(monkeypatch: MonkeyPatch, tmp_path: Path):
    spec = write_spec_without_metric(tmp_path)

    metric = tuned_metric(monkeypatch, tmp_path / "out", spec, settings=SETTINGS_WITH_METRIC)
    assert metric == "RecipRank"


def test_tune_spec_metric_overrides_default_from_settings(monkeypatch: MonkeyPatch, tmp_path: Path):
    metric = tuned_metric(
        monkeypatch, tmp_path / "out", SPEC_WITH_METRIC, settings=SETTINGS_WITH_METRIC
    )
    assert metric == "RMSE"


def test_tune_metric_option_overrides_default_from_settings(
    monkeypatch: MonkeyPatch, tmp_path: Path
):
    spec = write_spec_without_metric(tmp_path)

    metric = tuned_metric(
        monkeypatch, tmp_path / "out", spec, "--metric", "NDCG", settings=SETTINGS_WITH_METRIC
    )
    assert metric == "NDCG"


def test_tune_falls_back_to_rbp(monkeypatch: MonkeyPatch, tmp_path: Path):
    spec = write_spec_without_metric(tmp_path)

    metric = tuned_metric(monkeypatch, tmp_path / "out", spec)
    assert metric == "RBP"
