# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from pytest import fixture, importorskip

from lenskit.logging import Task
from lenskit.schemas.tuning import TuningSpec

if TYPE_CHECKING:
    import optuna

    from lenskit.tuning._optuna.results import OptunaTuneResults
else:
    optuna = importorskip("optuna")
    OptunaTuneResults = importorskip("lenskit.tuning._optuna.results").OptunaTuneResults

RMSE_SPEC = Path("pipelines/als-explicit-search.toml")
RBP_SPEC = Path("pipelines/als-implicit-search.toml")

# per-epoch values; the middle epoch is best, so first, last, and wrong-direction all differ
RMSE_EPOCHS = [0.95, 0.91, 0.93]
RBP_EPOCHS = [0.10, 0.14, 0.12]
# best at the last epoch, to tell trials apart
RMSE_EPOCHS_LATER = [0.99, 0.97, 0.96]
# first two epochs tie; the first should win
RMSE_EPOCHS_TIED = [0.91, 0.91, 0.93]


@fixture(scope="function", autouse=True)
def disable_optuna_log(caplog):
    with caplog.at_level(logging.WARNING, logger="optuna"):
        yield


def iterative_results(
    spec_file: Path, direction: str, *trial_epochs: list[float]
) -> OptunaTuneResults:
    spec = TuningSpec.load(spec_file)
    study = optuna.create_study(direction=direction)
    for i, epochs in enumerate(trial_epochs):
        study.add_trial(
            optuna.trial.create_trial(
                params={"param": i},
                distributions={"param": optuna.distributions.IntDistribution(0, len(trial_epochs))},
                # like the tuner, the final value is the last epoch's
                value=epochs[-1],
                intermediate_values=dict(enumerate(epochs)),
            )
        )
    return OptunaTuneResults(
        spec=spec, study=study, iterative=True, task=Task("test tuning results")
    )


def test_best_result_uses_lowest_epoch_when_minimizing():
    results = iterative_results(RMSE_SPEC, "minimize", RMSE_EPOCHS)

    best = results.best_result()
    assert best["RMSE"] == 0.91
    assert best["epochs"] == 2
    assert best["final_metric"] == 0.93


def test_best_result_uses_highest_epoch_when_maximizing():
    results = iterative_results(RBP_SPEC, "maximize", RBP_EPOCHS)

    best = results.best_result()
    assert best["RBP"] == 0.14
    assert best["epochs"] == 2
    assert best["final_metric"] == 0.12


def test_best_result_uses_first_of_tied_epochs():
    results = iterative_results(RMSE_SPEC, "minimize", RMSE_EPOCHS_TIED)

    best = results.best_result()
    assert best["RMSE"] == 0.91
    assert best["epochs"] == 1


def test_best_config_epochs_when_minimizing():
    results = iterative_results(RMSE_SPEC, "minimize", RMSE_EPOCHS)

    assert results.best_config()["epochs"] == 2


def test_best_result_config_matches_best_config():
    results = iterative_results(RMSE_SPEC, "minimize", RMSE_EPOCHS)

    assert results.best_result()["config"] == results.best_config()


def test_trials_use_each_trials_best_epoch_when_minimizing():
    results = iterative_results(RMSE_SPEC, "minimize", RMSE_EPOCHS, RMSE_EPOCHS_LATER)

    first, second = results.trials()
    assert first["RMSE"] == 0.91
    assert first["epochs"] == 2
    assert first["config"]["epochs"] == 2
    assert second["RMSE"] == 0.96
    assert second["epochs"] == 3
    assert second["config"]["epochs"] == 3


def test_result_params_exclude_epochs():
    results = iterative_results(RMSE_SPEC, "minimize", RMSE_EPOCHS, RMSE_EPOCHS_LATER)

    # epochs is not searched, so it belongs in the config but not the sampled params
    assert results.best_result()["params"] == {"param": 0}
    assert [t["params"] for t in results.trials()] == [{"param": 0}, {"param": 1}]
