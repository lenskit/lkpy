# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from pytest import mark, raises

from lenskit.cli.profile.summarize import _load_profile_summary, summarize_profile
from lenskit.data import xopen
from lenskit.pipeline import Lazy, PipelineBuilder, PipelineProfiler

from .test_pipeline_clone import PrefixConfig, Prefixer


def _upper(text: str) -> str:
    return text.upper()


def _with_lazy_fallback(primary: str, backup: Lazy[str]) -> str:
    resolved = backup.get()
    return f"{primary}:{resolved}"


def test_basic_profile(tmp_path: Path):
    builder = PipelineBuilder()
    msg = builder.create_input("msg", str)
    builder.add_component("prefix", Prefixer, PrefixConfig(prefix="scroll named "), msg=msg)
    builder.default_component("prefix")
    pipe = builder.build()

    pipe_file = tmp_path / "profile.csv"
    with PipelineProfiler(pipe, pipe_file) as profiler:
        pipe.run("prefix", msg="hello", _profile=profiler)

    assert pipe_file.exists()
    df = pd.read_csv(pipe_file)
    assert list(df.columns) == ["prefix"]
    assert len(df) == 1

    # very short time - less than 100ms (recorded in nanoseconds)
    assert df.loc[0, "prefix"] < 100_000_000


def test_chrome_trace_single_and_multiple_runs(tmp_path: Path):
    builder = PipelineBuilder(name="greeting")
    msg = builder.create_input("msg", str)
    pref = builder.add_component("prefix", Prefixer, PrefixConfig(prefix="hi "), msg=msg)
    builder.add_component("shout", _upper, text=pref)
    builder.default_component("shout")
    pipe = builder.build()

    trace_file = tmp_path / "profile.json"
    with PipelineProfiler(pipe, trace_file) as profiler:
        assert profiler.format == "chrome"
        assert pipe.run("shout", msg="alice", _profile=profiler) == "HI ALICE"
        assert pipe.run("shout", msg="bob", _profile=profiler) == "HI BOB"

    payload = json.loads(trace_file.read_text("utf8"))
    assert isinstance(payload, dict)
    events = payload["traceEvents"]
    assert isinstance(events, list)

    meta_events = [e for e in events if e["ph"] == "M"]
    assert [e["name"] for e in meta_events] == ["process_name", "thread_name"]
    assert meta_events[0]["pid"] == os.getpid()
    assert meta_events[1]["pid"] == os.getpid()
    assert meta_events[1]["tid"] == threading.get_native_id()

    run_events = [e for e in events if e["ph"] == "X" and e["cat"] == "pipeline"]
    comp_events = [e for e in events if e["ph"] == "X" and e["cat"] == "component"]
    assert len(run_events) == 2
    assert len(comp_events) == 4
    assert [e["name"] for e in comp_events] == ["prefix", "shout", "prefix", "shout"]

    for ev in run_events + comp_events:
        assert ev["ts"] >= 0.0
        assert ev["dur"] >= 0.0
        assert ev["dur"] < 100_000.0  # < 100ms in microseconds
        assert ev["pid"] == os.getpid()
        assert ev["tid"] == threading.get_native_id()
        assert ev["args"] == {"pipeline": "greeting"}

    assert run_events[0]["ts"] <= comp_events[0]["ts"] <= comp_events[1]["ts"]
    assert (
        comp_events[1]["ts"] + comp_events[1]["dur"]
        <= run_events[0]["ts"] + run_events[0]["dur"] + 1e-6
    )
    assert run_events[0]["ts"] + run_events[0]["dur"] <= run_events[1]["ts"] + 1e-6


def test_chrome_trace_nested_lazy_component(tmp_path: Path):
    def slow_backup(msg: str) -> str:
        time.sleep(0.001)
        return msg.strip()

    builder = PipelineBuilder(name="lazy-pipe")
    msg = builder.create_input("msg", str)
    backup = builder.add_component("backup", slow_backup, msg=msg)
    builder.add_component("outer", _with_lazy_fallback, primary=msg, backup=backup)
    pipe = builder.build()

    trace_file = tmp_path / "lazy.json"
    with PipelineProfiler(pipe, trace_file) as profiler:
        res = pipe.run("outer", msg="ok", _profile=profiler)
    assert res == "ok:ok"

    events = json.loads(trace_file.read_text("utf8"))["traceEvents"]
    comp_events = [e for e in events if e["ph"] == "X" and e["cat"] == "component"]
    assert [e["name"] for e in comp_events] == ["outer", "backup"]

    outer_ev, inner_ev = comp_events
    assert outer_ev["ts"] <= inner_ev["ts"]
    assert inner_ev["dur"] >= 500.0  # >= 0.5ms in microseconds
    assert inner_ev["ts"] + inner_ev["dur"] <= outer_ev["ts"] + outer_ev["dur"] + 1e-6


def test_chrome_trace_empty_and_idempotent_close(tmp_path: Path):
    builder = PipelineBuilder()
    msg = builder.create_input("msg", str)
    builder.add_component("upper", _upper, text=msg)
    pipe = builder.build()

    trace_file = tmp_path / "empty.json"
    profiler = PipelineProfiler(pipe, trace_file)
    profiler.set_stages(["upper"])
    profiler.close()
    profiler.close()
    # Late records after close are ignored rather than failing on closed I/O.
    pipe.run("upper", msg="late", _profile=profiler)

    payload = json.loads(trace_file.read_text("utf8"))
    assert payload == {"traceEvents": []}


@mark.parametrize(
    ("filename", "explicit_fmt", "expected_fmt"),
    [
        ("trace.json", None, "chrome"),
        ("trace.json.gz", None, "chrome"),
        ("profile.csv", None, "csv"),
        ("profile.csv.gz", None, "csv"),
        ("custom.trace", "chrome", "chrome"),
        ("custom.out", "csv", "csv"),
    ],
)
def test_profile_format_selection_and_compression(
    tmp_path: Path, filename: str, explicit_fmt, expected_fmt: str
):
    builder = PipelineBuilder()
    msg = builder.create_input("msg", str)
    builder.add_component("upper", _upper, text=msg)
    pipe = builder.build()

    out_path = tmp_path / filename
    with PipelineProfiler(pipe, out_path, format=explicit_fmt) as profiler:
        assert profiler.format == expected_fmt
        pipe.run("upper", msg="hello", _profile=profiler)

    with xopen(out_path, "rt") as f:
        text = f.read()

    if expected_fmt == "chrome":
        payload = json.loads(text)
        comp = [e for e in payload["traceEvents"] if e["ph"] == "X" and e["cat"] == "component"]
        assert len(comp) == 1
        assert comp[0]["name"] == "upper"
    else:
        lines = text.strip().splitlines()
        assert lines[0] == "upper"
        assert len(lines) == 2


def test_profile_invalid_format_and_record_validation(tmp_path: Path):
    builder = PipelineBuilder()
    msg = builder.create_input("msg", str)
    builder.add_component("upper", _upper, text=msg)
    pipe = builder.build()

    with raises(ValueError, match="unsupported profile format"):
        PipelineProfiler(pipe, tmp_path / "bad.out", format="xml")  # type: ignore[arg-type]

    with PipelineProfiler(pipe, tmp_path / "raw.csv") as csv_prof:
        csv_prof.set_stages(["upper"])
        csv_prof.record({"upper": 1234.0})

    with (
        PipelineProfiler(pipe, tmp_path / "trace.json") as chrome_prof,
        raises(TypeError, match="RunProfile"),
    ):
        chrome_prof.record({"upper": 1234.0})


def test_chrome_trace_multiprocess_sink_and_threads(tmp_path: Path):
    builder = PipelineBuilder(name="threaded")
    msg = builder.create_input("msg", str)
    builder.add_component("upper", _upper, text=msg)
    pipe = builder.build()

    trace_file = tmp_path / "threaded.json.gz"
    with PipelineProfiler(pipe, trace_file) as profiler:
        sink = profiler.multiprocess()
        assert sink.multiprocess() is sink

        def worker(i: int) -> str:
            time.sleep(0.001)
            return pipe.run("upper", msg=f"item-{i}", _profile=sink)

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="lk-prof-test") as pool:
            results = list(pool.map(worker, range(6)))

    assert results == [f"ITEM-{i}" for i in range(6)]

    with xopen(trace_file, "rt") as f:
        events = json.load(f)["traceEvents"]

    comp_events = [e for e in events if e["ph"] == "X" and e["cat"] == "component"]
    thread_meta = [e for e in events if e["ph"] == "M" and e["name"] == "thread_name"]
    assert len(comp_events) == 6
    assert len(thread_meta) >= 1
    recorded_tids = {e["tid"] for e in comp_events}
    meta_tids = {e["tid"] for e in thread_meta}
    assert recorded_tids == meta_tids


def test_cli_summarize_csv_and_chrome_trace(tmp_path: Path):
    builder = PipelineBuilder(name="sum-pipe")
    msg = builder.create_input("msg", str)
    pref = builder.add_component("prefix", Prefixer, PrefixConfig(prefix="hi "), msg=msg)
    builder.add_component("shout", _upper, text=pref)
    pipe = builder.build()

    csv_file = tmp_path / "prof.csv"
    json_file = tmp_path / "prof.json.gz"
    with (
        PipelineProfiler(pipe, csv_file) as csv_prof,
        PipelineProfiler(pipe, json_file) as json_prof,
    ):
        for i in range(4):
            pipe.run("shout", msg=f"u{i}", _profile=csv_prof)
            pipe.run("shout", msg=f"u{i}", _profile=json_prof)

    csv_summary = _load_profile_summary(csv_file)
    json_summary = _load_profile_summary(json_file)
    assert list(csv_summary.index) == ["prefix", "shout"]
    assert list(json_summary.index) == ["prefix", "shout"]
    assert list(json_summary.columns) == ["mean", "std", "median", "95%ile"]

    runner = CliRunner()
    res_csv = runner.invoke(summarize_profile, [str(csv_file)])
    assert res_csv.exit_code == 0
    assert "prefix" in res_csv.output
    assert "shout" in res_csv.output

    res_json = runner.invoke(summarize_profile, [str(json_file)])
    assert res_json.exit_code == 0
    assert "prefix" in res_json.output
    assert "shout" in res_json.output
