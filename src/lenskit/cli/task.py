# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from pathlib import Path
from subprocess import check_call

import click
from humanize import metric

from lenskit.logging import Task, get_logger, stdout_console

_log = get_logger(__name__)
_gh_out: Path | None = None


@click.command("task")
@click.option(
    "-l",
    "--label",
    metavar="LABEL",
    default="cli-task",
    help="Human-readable task label",
)
@click.argument("args", nargs=-1)
def task(label: str, args: list[str]):  # pragma: nocover
    """
    Run a task with LensKit task tracking.
    """
    console = stdout_console()
    _log.warning("the task command is an internal-only command for debugging")

    with Task(label) as task:
        _log.info("running command %s", " ".join(args))
        check_call(args)

    if task.system_power is not None:
        _log.info("task consumed %s", metric(task.system_power / 3600, "Wh"))
    console.print(task)
