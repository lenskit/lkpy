# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from pathlib import Path

from pytest import fixture, importorskip, mark, raises, skip

from lenskit.data import from_interactions_df
from lenskit.splitting import sample_records
from lenskit.tuning import TuningSpec


@fixture(params=["optuna", "ray"])
def tuner_class(request):
    match request.param:
        case "optuna":
            try:
                import optuna
            except ImportError:
                skip("optuna not available")

            from lenskit.tuning import PipelineTuner

            yield PipelineTuner
        case "ray":
            try:
                from lenskit.tuning import RayPipelineTuner
            except ImportError:
                skip("ray not available")

            yield RayPipelineTuner


@mark.slow
@mark.eval
def test_tune_bias(ml_100k, tmp_path, tuner_class):
    # mostly just test that it runs… we aren't checking final results
    spec = TuningSpec.load(Path("pipelines/bias-search.toml"))
    spec.search.max_points = 5
    tuner = tuner_class(spec, Path(tmp_path))
    split = sample_records(from_interactions_df(ml_100k), 20000)

    tuner.set_data(split.train, split.test)

    result = tuner.run()
    assert result.num_trials() == 5
    print(result.best_result())


@mark.parametrize("error_action", ["continue", "abort"])
def test_tune_trial_failure(tmp_path, monkeypatch, error_action):
    importorskip("optuna")

    from optuna import create_study
    from optuna.trial import TrialState

    from lenskit.tuning import PipelineTuner

    spec = TuningSpec.load(Path("pipelines/bias-search.toml"))
    spec.search.max_points = 3
    spec.search.error_action = error_action

    tuner = PipelineTuner(spec, tmp_path)
    monkeypatch.setattr(tuner.settings, "jobs", 1)

    study = create_study()

    def run_simple_trial(study, trial, config):
        if trial.number == 0:
            raise MemoryError("simulated memory error")

        study.tell(trial, 0.5, state=TrialState.COMPLETE)

    monkeypatch.setattr(tuner, "_run_simple_trial", run_simple_trial)

    if error_action == "abort":
        with raises(MemoryError, match="simulated memory error"):
            tuner._run_study(study)

        assert len(study.trials) == 1
        assert study.trials[0].state == TrialState.FAIL

    else:
        tuner._run_study(study)

        assert len(study.trials) == 3
        assert study.trials[0].state == TrialState.FAIL
        assert study.trials[1].state == TrialState.COMPLETE
        assert study.trials[2].state == TrialState.COMPLETE
