# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from dataclasses import dataclass
from typing import override

import numpy as np
from optuna import Study
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState
from pydantic import JsonValue

from lenskit.schemas.tuning import TuningSpec

from .._base import TuneResults
from .._measure import metric_label
from .point import SearchPoint


@dataclass
class OptunaTuneResults(TuneResults):
    spec: TuningSpec
    study: Study
    iterative: bool

    def num_trials(self) -> int:
        return len([t for t in self.study.trials if t.state != TrialState.FAIL])

    def num_failed(self) -> int:
        return len([t for t in self.study.trials if t.state == TrialState.FAIL])

    @override
    def trials(self) -> Iterable[dict[str, JsonValue]]:
        for trial in self.study.trials:
            if trial.state != TrialState.FAIL:
                yield self._trial_result(trial)

    @override
    def epochs(self) -> Iterable[dict[str, JsonValue]]:
        if not self.iterative:
            return

        metric = metric_label(self.spec.search)
        for n, trial in enumerate(self.study.trials):
            if trial.state == TrialState.FAIL:
                continue

            for i in range(trial.last_step + 1):
                out_row = {
                    "trial": n,
                    "epoch": i,
                    metric: trial.intermediate_values.get(i),
                }
                yield out_row

    def best_config(self):
        return self._trial_config(self.study.best_trial)

    def best_result(self) -> dict[str, JsonValue]:
        return self._trial_result(self.study.best_trial)

    def _best_epoch(self, trial: FrozenTrial) -> int:
        """
        Get the index of a trial's best epoch (the first, if tied) in the study direction.
        """
        assert trial.last_step is not None
        vals = [trial.intermediate_values.get(i) for i in range(trial.last_step + 1)]
        match self.study.direction:
            case StudyDirection.MAXIMIZE:
                return np.argmax(vals).item()
            case StudyDirection.MINIMIZE:
                return np.argmin(vals).item()
            case _:  # pragma: nocover
                raise RuntimeError("unexpected study direction")

    def _trial_result(
        self, trial: FrozenTrial, *, include_config: bool = True
    ) -> dict[str, JsonValue]:
        metric = metric_label(self.spec.search)
        result: dict[str, JsonValue]

        if self.iterative:
            epoch = self._best_epoch(trial)
            result = {
                metric: trial.intermediate_values[epoch],
                "epochs": epoch + 1,
                "attempted_epochs": len(trial.intermediate_values),
                "final_metric": trial.value,
            }
        else:
            result = {metric: trial.value}

        if include_config:
            result["params"] = trial.params
            result["config"] = self._trial_config(trial)
        return result

    def _trial_config(self, trial: FrozenTrial) -> dict[str, JsonValue]:
        point = SearchPoint(dict(trial.params))
        if self.iterative:
            point.params["epochs"] = self._best_epoch(trial) + 1

        return point.to_config()
