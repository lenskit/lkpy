# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from pathlib import Path

from pytest import raises, skip

from lenskit.config import LenskitSettings, reconfigure
from lenskit.metrics import ListLength
from lenskit.schemas.tuning import MetricConfig, TuningSpec

test_dir = Path(__file__).parent
root_dir = test_dir.parent.parent


def test_tuner_spec():
    spec = TuningSpec.load(Path("pipelines/iknn-explicit-search.toml"))
    assert len(spec.space) == 1
    assert spec.component_name == "scorer"


def test_tuner_merge_defaults():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    with reconfigure(
        LenskitSettings.model_validate(
            {"tuning": {"defaults": {"max_points": 42, "max_epochs": 15}}}
        )
    ):
        spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
        tuner = PipelineTuner(spec)

        assert tuner.spec.search.max_points == 30
        assert tuner.spec.search.max_epochs == 15


def test_tuner_external_config():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    spec = TuningSpec.load(root_dir / "pipelines/slim-search.toml")
    tuner = PipelineTuner(spec)

    pipe = tuner.pipeline
    assert pipe.components["scorer"].config["max_nbrs"] == 500


def test_tuner_inline_config():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    spec = TuningSpec.load(test_dir / "slim-inline-pipeline.toml")
    tuner = PipelineTuner(spec)

    pipe = tuner.pipeline
    assert pipe.components["scorer"].config["max_nbrs"] == 500


def test_ray_tuner_space():
    try:
        from lenskit.tuning import RayPipelineTuner
    except ImportError:
        skip("ray not available")

    spec = TuningSpec.load(Path("pipelines/iknn-explicit-search.toml"))
    tuner = RayPipelineTuner(spec)

    space = tuner.search_space()
    assert space is not None


def test_tuner_metric_label():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
    spec.search.metric = MetricConfig.model_validate({"name": "NDCG", "n": 5})
    tuner = PipelineTuner(spec)

    assert tuner.metric == "NDCG@5"


def test_tuner_maximizes_rbp():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    # this spec sets metric = "RBP"
    spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
    tuner = PipelineTuner(spec)

    assert tuner.mode == "max"


def test_tuner_minimizes_rmse():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    # this spec sets metric = "RMSE"
    spec = TuningSpec.load(Path("pipelines/bias-search.toml"))
    tuner = PipelineTuner(spec)

    assert tuner.mode == "min"


def test_tuner_mode_needs_direction():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
    tuner = PipelineTuner(spec)
    # the tuner rejects such metrics at setup, so set one afterwards
    tuner.objective = ListLength()
    with raises(ValueError, match="no optimization direction"):
        _ = tuner.mode


def test_tuner_spec_metric_overrides_default_table():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    with reconfigure(
        LenskitSettings.model_validate(
            {"tuning": {"defaults": {"metric": {"name": "NDCG", "n": 5}}}}
        )
    ):
        # this spec sets metric = "RBP"
        spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
        tuner = PipelineTuner(spec)

        assert tuner.spec.search.metric == "RBP"
        assert tuner.metric == "RBP"


def test_tuner_rejects_unknown_metric():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
    spec.search.metric = "NotAMetric"
    with raises(ValueError, match="unknown metric"):
        PipelineTuner(spec)


def test_tuner_rejects_prediction_metric_without_predictor():
    try:
        from lenskit.tuning import PipelineTuner
    except ImportError:
        skip("optuna not available")

    # the implicit ALS pipeline only recommends, so there are no predictions for RMSE
    spec = TuningSpec.load(Path("pipelines/als-implicit-search.toml"))
    spec.search.metric = "RMSE"
    with raises(ValueError, match="rating-predictor"):
        PipelineTuner(spec)
