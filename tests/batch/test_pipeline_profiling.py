# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import json
from pathlib import Path

import pandas as pd

from pytest import mark

from lenskit.basic import BiasScorer
from lenskit.batch import BatchPipelineRunner
from lenskit.pipeline import PipelineProfiler, topn_pipeline
from lenskit.splitting import TTSplit

from .test_batch_pipeline import MLB, ml_split, mlb


@mark.parametrize("ncpus", [1, 2])
@mark.parametrize("ext", ["csv", "json"])
@mark.eval
def test_bias_batch(tmp_path: Path, ml_split: TTSplit, ncpus: int | None, ext: str):
    algo = BiasScorer(damping=5)
    pipeline = topn_pipeline(algo, predicts_ratings=True, n=20)
    pipeline.train(ml_split.train)

    file = tmp_path / f"profile.{ext}"

    with PipelineProfiler(pipeline, file) as profiler:
        runner = BatchPipelineRunner(n_jobs=ncpus, profiler=profiler)
        runner.recommend()

        _results = runner.run(pipeline, ml_split.test)

    if ext == "csv":
        prof = pd.read_csv(file)
        assert list(prof.columns) == pipeline.component_names()
        assert len(prof) == len(ml_split.test)
        # is the scorer the right time? >1µs, <25ms
        assert prof["scorer"].mean() > 1000
        assert prof["scorer"].mean() < 25_000_000
    else:
        events = json.loads(file.read_text("utf8"))["traceEvents"]
        runs = [e for e in events if e["ph"] == "X" and e["cat"] == "pipeline"]
        scorers = [
            e
            for e in events
            if e["ph"] == "X" and e["cat"] == "component" and e["name"] == "scorer"
        ]
        assert len(runs) == len(ml_split.test)
        assert len(scorers) == len(ml_split.test)
        mean_us = sum(e["dur"] for e in scorers) / len(scorers)
        assert 1.0 < mean_us < 25_000.0
