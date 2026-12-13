# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Hyperparameter search.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import click
from humanize import metric as human_metric
from humanize import precisedelta

from lenskit.config import lenskit_config
from lenskit.logging import get_logger, stdout_console
from lenskit.schemas.tuning import ErrorAction
from lenskit.tuning import TuningSpec

_log = get_logger(__name__)


@click.command("tune")
@click.option(
    "-T", "--training-data", type=Path, required=True, help="path to the training dataset"
)
@click.option(
    "-V",
    "--valid-data",
    "--tuning-data",
    "tuning_data",
    type=Path,
    required=True,
    help="path to the tuning/validation data",
)
@click.option("--random", "method", flag_value="random", help="use random search")
@click.option(
    "--hyperopt", "method", flag_value="hyperopt", help="use HyperOpt search (requires Ray)"
)
@click.option(
    "--tpe",
    "method",
    flag_value="tpe",
    default="tpe",
    help="use Optuna TPE search (default)",
)
@click.option(
    "--ray", "use_ray", is_flag=True, help="use Ray Tune instead of the direct Optuna search"
)
@click.option("-j", "--job-limit", type=int, help="limit for concurrent tuning jobs")
@click.option(
    "--max-points", type=int, metavar="N", help="maximum number of configurations to test"
)
@click.option(
    "-m",
    "--metric",
    type=click.Choice(["RMSE", "RBP", "LogRBP", "RecipRank", "NDCG"]),
    help="the metric to optimize (default: from the search spec or tuning defaults, else RBP)",
)
@click.option(
    "--save-pipeline", type=Path, metavar="FILE", help="Save best pipeline configuration to FILE"
)
@click.option(
    "--on-error",
    type=click.Choice(["abort", "continue"], case_sensitive=False),
    help="What to do when a trial fails.",
)
@click.argument("SEARCH_SPEC", type=Path)
@click.argument("OUT", type=Path)
def tune(
    *,
    search_spec: Path,
    out: Path,
    method: Literal["random", "hyperopt", "tpe"] | None,
    on_error: ErrorAction | None,
    use_ray: bool,
    max_points: int | None,
    job_limit: int | None,
    metric: str | None,
    training_data: Path,
    tuning_data: Path,
    save_pipeline: Path | None,
):
    """
    Tune pipeline hyperparameters.
    """
    console = stdout_console()
    os.environ["RAY_AIR_NEW_OUTPUT"] = "0"

    if method != "tpe" and not use_ray:  # pragma: nocover
        _log.error("search method %s only supported with Ray", method)
        raise click.UsageError("unsupported method")

    spec = TuningSpec.load(search_spec)
    # override settings from command line
    spec.search.update_max_points(max_points)
    if metric is not None:
        spec.search.metric = metric
        # the spec's direction was for its own metric
        spec.search.direction = None
    if method is not None:
        spec.search.method = method
    if on_error is not None:
        spec.search.error_action = on_error

    # default to RBP before building the tuner, so the tuner checks it
    defaults = lenskit_config().tuning.defaults
    if spec.search.metric is None and (defaults is None or defaults.metric is None):
        _log.info("no metric configured, optimizing RBP")
        spec.search.metric = "RBP"

    out.mkdir(exist_ok=True, parents=True)

    # set up the tuning controller
    if use_ray:
        import ray
        import ray.tune.utils.log

        from lenskit.parallel.ray import init_cluster
        from lenskit.tuning import RayPipelineTuner

        ray.tune.utils.log.set_verbosity(0)

        try:
            ray.init(address="auto")
            _log.info("connected to existing Ray cluster")
        except ConnectionError:
            # use global parallel setup for tuning
            init_cluster(global_logging=True)

        controller = RayPipelineTuner(spec, out)
    else:
        from lenskit.tuning import PipelineTuner

        controller = PipelineTuner(spec, out)

    if job_limit is not None:
        controller.settings.jobs = job_limit
    controller.set_data(training_data, tuning_data)

    with open(out / "config.json", "wt") as jsf:
        print(controller.spec.model_dump_json(indent=2), file=jsf)

    _log.info("starting hyperparameter search")
    results = controller.run()
    _log.info("finished hyperparameter search")

    best = results.best_result()

    if save_pipeline is not None:
        _log.info("saving pipeline to %s", save_pipeline)
        pipe_json = results.best_pipeline().model_dump_json(indent=2)
        save_pipeline.write_text(pipe_json + "\n")

    console.print("[bold yellow]Hyperparameter search completed![/bold yellow]")
    objective = controller.metric
    console.print(f"Best {objective} is [bold red]{best[objective]:.3f}[/bold red]")
    assert results.task.duration is not None
    line = f"[bold magenta]{results.num_trials()}[/bold magenta] trials took [bold cyan]{precisedelta(results.task.duration)}[/bold cyan]"
    if results.task.system_power:
        line += " and consumed [bold green]{}[/bold green]".format(
            human_metric(results.task.system_power / 3600, unit="Wh")
        )
    console.print(line)
    console.print("Trial result:", best)

    results.save_results(out)
