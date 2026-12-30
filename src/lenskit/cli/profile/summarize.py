# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import click
import pandas as pd
from rich.table import Table

from lenskit.data import xopen
from lenskit.logging import stdout_console
from lenskit.pipeline._profiling import ProfileFormat, _detect_profile_format


def _load_profile_summary(file: Path, fmt: ProfileFormat | None = None) -> pd.DataFrame:
    resolved_fmt = fmt if fmt is not None else _detect_profile_format(file)
    if resolved_fmt == "csv":
        with xopen(file, "rt") as f:
            prof = pd.read_csv(f)
        prof = prof / 1_000_000
        summary = prof.agg(["mean", "std", "median"]).T
        assert isinstance(summary, pd.DataFrame)
        summary["95%ile"] = prof.quantile(0.95)
        summary.index.name = "Stage"
        return summary

    if resolved_fmt != "chrome":  # pragma: nocover
        raise ValueError(f"unsupported profile format: {resolved_fmt!r}")

    with xopen(file, "rt") as f:
        payload = json.load(f)

    events = payload["traceEvents"] if isinstance(payload, dict) else payload
    stage_ms: dict[str, list[float]] = defaultdict(list)
    for event in events:
        if event.get("ph") == "X" and event.get("cat") == "component":
            stage_ms[str(event["name"])].append(float(event["dur"]) / 1_000.0)

    rows: dict[str, dict[str, float]] = {}
    for stage, durations in stage_ms.items():
        series = pd.Series(durations, dtype="float64")
        rows[stage] = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "median": float(series.median()),
            "95%ile": float(series.quantile(0.95)),
        }

    summary = pd.DataFrame.from_dict(
        rows, orient="index", columns=["mean", "std", "median", "95%ile"]
    )
    summary.index.name = "Stage"
    return summary


@click.command("summarize")
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["csv", "chrome"]),
    default=None,
    help="Profile file format (inferred from FILE extension by default).",
)
@click.argument("FILE", type=Path, required=True)
def summarize_profile(file: Path, fmt: ProfileFormat | None = None) -> None:
    """
    Summarize a pipeline profile (CSV or Chrome Event Trace JSON).
    """

    console = stdout_console()
    summary = _load_profile_summary(file, fmt)

    tbl = Table(title="Stage Timing (ms)")
    tbl.add_column("Stage", justify="left")
    for c in summary.columns:
        tbl.add_column(c, justify="right")

    for row in summary.itertuples():
        tbl.add_row(row[0], *[f"{r:.4f}" for r in row[1:]])

    console.print(tbl)
