# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Simple (non-iterative) evaluation of points.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import ray.tune
import ray.tune.result
import torch
from pydantic_core import to_json

from lenskit.logging import Task, get_logger
from lenskit.logging.multiprocess import send_task
from lenskit.pipeline import Component, Pipeline, PipelineBuilder
from lenskit.pipeline.components import Placeholder
from lenskit.pipeline.nodes import ComponentConstructorNode, ComponentInstanceNode
from lenskit.random import make_seed
from lenskit.splitting import TTSplit
from lenskit.state import ParameterContainer
from lenskit.training import ModelTrainer, TrainingOptions, UsesTrainer

from .._measure import measure_pipeline
from .job import TuningJobData

_log = get_logger(__name__)


class IterativeEval(ray.tune.Trainable):
    """
    A simple hyperparameter point evaluator using non-iterative model training.
    """

    job: TuningJobData
    data: TTSplit
    task: Task

    pipeline: Pipeline
    trainer: ModelTrainer

    def setup(self, config, job):
        self.job = job
        self.data = self.job.data
        name = self.job.pipeline.meta.name

        self.task = Task(
            label=f"tune {name}",
            tags=["tune"],
            reset_hwm=True,
            subprocess=True,
        )

        comp_name = self.job.spec.component_name
        assert comp_name is not None
        _log.info("setting up base pipeline %s", name)
        pb = PipelineBuilder.from_config(self.job.pipeline)
        comp_node = pb.node(comp_name)
        assert isinstance(comp_node, ComponentConstructorNode)
        assert isinstance(comp_node.constructor, type)

        pb.replace_component(comp_name, Placeholder)
        wrapper_pipe = pb.build()

        _log.info("pre-training pipeline %s on %s", name, self.data.name)
        wrapper_pipe.train(self.data.train)

        _log.info("adding untrained scorer to %s", name)
        cfg_pipe = self.job.pipeline.merge_component_configs({comp_name: config})
        pb = PipelineBuilder.from_pipeline(wrapper_pipe)
        pb.replace_component(
            comp_name, comp_node.constructor, cfg_pipe.components[comp_name].config
        )
        self.pipeline = pb.build()
        comp_node = self.pipeline.node(comp_name)

        assert isinstance(comp_node, ComponentInstanceNode)
        self.scorer = comp_node.component

        assert isinstance(self.scorer, Component)
        assert isinstance(self.scorer, UsesTrainer)

        send_task(self.task)

        _log.info("creating model trainer for %s", name)
        options = TrainingOptions(
            rng=make_seed(self.job.random_seed, to_json(self.scorer.dump_config()))
        )
        self.trainer = self.scorer.create_trainer(self.data.train, options)
        send_task(self.task)

    def step(self):
        epoch = self.iteration
        epoch_limit = self.job.spec.search.max_epochs

        with Task(f"epoch {self.iteration}", tags=["tuning", "epoch"]) as e_task:
            _log.debug("beginning training epoch %d", epoch)
            with Task(
                f"training epoch {self.iteration}", tags=["tuning", "epoch", "train"]
            ) as t_task:
                vals = self.trainer.train_epoch()
            _log.debug(
                "epoch %d training finished in %s (result: %s)",
                epoch,
                t_task.friendly_duration,
                vals,
            )

            _log.debug("epoch %d: generating %d recommendations", epoch, len(self.data.test))
            with Task(
                f"measuring epoch {self.iteration}", tags=["tuning", "epoch", "measure"]
            ) as m_task:
                metrics = measure_pipeline(self.job.spec, self.pipeline, self.data.test)
                metrics["max_epochs"] = epoch_limit
                if epoch == epoch_limit:
                    metrics[ray.tune.result.DONE] = True

            metrics["epoch_train_s"] = t_task.duration
            metrics["epoch_measure_s"] = m_task.duration
            _log.debug("epoch %d measurement finished in %s", epoch, m_task.friendly_duration)

        if epoch >= epoch_limit - 1:
            _log.debug("epoch limit hit, terminating")
            metrics[ray.tune.result.DONE] = True

        send_task(self.task)
        _log.info("epoch %d complete in %s", epoch, e_task.friendly_duration)
        return metrics

    def cleanup(self):
        self.trainer.finalize()

    def save_checkpoint(self, checkpoint_dir: str):
        cpdir = Path(checkpoint_dir)
        if isinstance(self.trainer, ParameterContainer):
            _log.info("saving checkpoint for epoch %d", self.iteration)
            torch.save(
                self.trainer.get_parameters(),
                cpdir / "model.pt",
                pickle_protocol=pickle.HIGHEST_PROTOCOL,
            )
        else:
            _log.warning("trainer does not implement ParameterContainer, pickling")
            with open(cpdir / "model.pkl", "wb") as pkf:
                pickle.dump(self.trainer, pkf)

    def load_checkpoint(self, checkpoint_dir: str):
        cpdir = Path(checkpoint_dir)

        _log.info("resuming from checkpoint for epoch %d", self.iteration)

        ptf = cpdir / "model.pt"
        if ptf.exists():
            assert isinstance(self.trainer, ParameterContainer)
            self.trainer.load_parameters(torch.load(ptf, weights_only=False))
        else:
            with open(cpdir / "model.pkl", "rb") as pkf:
                self.trainer = pickle.load(pkf)
