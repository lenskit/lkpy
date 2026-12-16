# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re

import lenskit.metrics
from lenskit import Pipeline
from lenskit.batch import BatchPipelineRunner
from lenskit.data import ItemList, ItemListCollection
from lenskit.logging import Task, get_logger
from lenskit.metrics import (
    DCG,
    MAE,
    NDCG,
    RBP,
    RMSE,
    Hit,
    ListMetric,
    LogRBP,
    MeasurementCollector,
    Metric,
    RecipRank,
)
from lenskit.metrics.predict import PredictMetric
from lenskit.pipeline._types import import_path_string
from lenskit.schemas.tuning import MetricConfig, SearchConfig, TuningSpec

_log = get_logger(__name__)


def measure_pipeline(
    spec: TuningSpec,
    pipe: Pipeline,
    test_users: ItemListCollection,
    train_task: Task | None = None,
    test_task: Task | None = None,
):
    rank_metrics: list[Metric] = [
        RBP(),
        LogRBP(),
        DCG(),
        NDCG(),
        NDCG(n=10),
        RecipRank(),
        Hit(),
        Hit(n=10),
    ]
    pred_metrics: list[Metric] = [RMSE(), MAE()]

    objective = objective_metric(spec.search)
    if isinstance(objective, PredictMetric):
        pred_metrics = _with_metric(pred_metrics, objective)
    elif objective is not None:
        rank_metrics = _with_metric(rank_metrics, objective)

    collector = MeasurementCollector()
    for metric in rank_metrics:
        collector.add_metric(metric)

    pred_collector = None

    runner = BatchPipelineRunner()
    runner.recommend(n=spec.search.list_length)
    if pipe.node("rating-predictor", missing=None) is not None:
        runner.predict()
        pred_collector = MeasurementCollector()
        for metric in pred_metrics:
            pred_collector.add_metric(metric)

    for result in runner.run_iter(pipe, test_users):
        log = _log.bind(key=result.key)
        log.debug("measuring recommendation list")

        recs = result.outputs["recommendations"]
        preds = result.outputs.get("predictions", None)
        test = test_users.lookup(result.key)
        assert test is not None

        assert isinstance(recs, ItemList)
        collector.add_list_measurement(recs, test)

        if preds is not None:
            assert pred_collector is not None
            assert isinstance(preds, ItemList)
            log.debug("measuring rating predictions")
            pred_collector.add_list_measurement(preds, test)

    agg_metrics: dict[str, object] = _collect_means(collector)

    if pred_collector is not None:
        agg_metrics.update(_collect_means(pred_collector))

    if train_task is not None:
        agg_metrics["TrainTask"] = train_task.task_id
        agg_metrics["TrainTime"] = train_task.duration
        agg_metrics["TrainCPU"] = train_task.cpu_time
    if test_task is not None:
        test_task.update_resources()
        agg_metrics["TestTask"] = test_task.task_id
        agg_metrics["TestTime"] = test_task.duration
        agg_metrics["TestCPU"] = test_task.cpu_time
    return agg_metrics


def objective_metric(search: SearchConfig) -> Metric | None:
    """
    Construct the metric that the search optimizes.

    Raises:
        ValueError:
            If the metric is unknown, its options are invalid, or it has no
            optimization direction.
        TypeError:
            If the name is not a metric, or the metric has no per-list mean to
            optimize.
    """
    match search.metric:
        case None:
            return None
        case MetricConfig(name=name) as cfg:
            options = cfg.options
        case str(name):
            options = {}
            # Name@N is shorthand for n=N, matching ranking metric labels
            if m := re.fullmatch(r"(\w+)@(\d+)", name):
                name = m.group(1)
                options = {"n": int(m.group(2))}

    if ":" in name or "." in name:
        try:
            cls = import_path_string(name)
        except (ImportError, AttributeError) as e:
            raise ValueError(f"cannot import metric {name}: {e}") from e
    else:
        cls = getattr(lenskit.metrics, name, None)

    if cls is None:
        raise ValueError(f"unknown metric {name}")
    elif not (isinstance(cls, type) and issubclass(cls, Metric)):
        raise TypeError(f"{name} is not a metric")

    try:
        metric = cls(**options)
    except TypeError as e:
        raise ValueError(f"invalid options for metric {name}: {e}") from e

    # the tuner needs a mean over lists (LogRBP gives a log mean)
    if not isinstance(metric, ListMetric | PredictMetric | LogRBP):
        raise TypeError(f"metric {name} has no per-list mean to optimize")
    if metric.OPT_DIRECTION is None:
        raise ValueError(f"metric {name} has no optimization direction (OPT_DIRECTION)")

    return metric


def metric_label(search: SearchConfig) -> str:
    """
    Get the label of the search metric, used as its key in the results.
    """
    metric = objective_metric(search)
    if metric is None:
        raise RuntimeError("no metric specified")
    return metric.label


def _with_metric(metrics: list[Metric], metric: Metric) -> list[Metric]:
    # replace any default with the same label, so their results don't collide
    return [m for m in metrics if m.label != metric.label] + [metric]


def _collect_means(collector: MeasurementCollector) -> dict[str, object]:
    summary = collector.summary_metrics()
    means = {}
    for name in collector.metric_names:
        if f"{name}.mean" in summary:
            means[name] = summary[f"{name}.mean"]
        elif f"{name}.logmean" in summary:
            means[name] = summary[f"{name}.logmean"]
        else:
            raise ValueError(f"No supported aggregate for metric {name}")

    return means
