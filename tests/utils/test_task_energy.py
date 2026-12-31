# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import json

import pytest

from lenskit.logging.tasks import Task


@pytest.mark.parametrize("system_key", ["system_power", "chassis_power"])
def test_legacy_task_energy(system_key):
    task = Task.model_validate_json(
        json.dumps(
            {
                "label": "legacy",
                "machine": None,
                system_key: 120.0,
                "cpu_power": 80.0,
                "gpu_power": 40.0,
            }
        )
    )

    assert task.system_energy == 120.0
    assert task.cpu_energy == 80.0
    assert task.gpu_energy == 40.0
    data = json.loads(task.model_dump_json())
    assert data["system_energy"] == 120.0
    assert data["cpu_energy"] == 80.0
    assert data["gpu_energy"] == 40.0
    assert not {"system_power", "chassis_power", "cpu_power", "gpu_power"} & data.keys()
    assert Task.model_validate_json(task.model_dump_json()).model_dump() == task.model_dump()


def test_task_energy_defaults():
    task = Task("unmeasured", machine=None)
    assert task.system_energy is None
    assert task.cpu_energy is None
    assert task.gpu_energy is None


def test_task_energy_measurement(monkeypatch):
    energy = {"system": 120.0, "cpu": 80.0, "gpu": 40.0}
    monkeypatch.setattr(
        "lenskit.logging.tasks.measure_power", lambda scope, duration: energy[scope]
    )

    with Task("measured", machine=None) as task:
        pass

    assert task.system_energy == 120.0
    assert task.cpu_energy == 80.0
    assert task.gpu_energy == 40.0
    stored = json.loads(task.model_dump_json())
    assert stored["system_energy"] == 120.0
    assert stored["cpu_energy"] == 80.0
    assert stored["gpu_energy"] == 40.0
