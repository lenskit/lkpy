# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
from collections.abc import Mapping
from csv import DictWriter
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, TextIO
from uuid import UUID, uuid4

from lenskit.data import xopen
from lenskit.logging import get_logger
from lenskit.logging.multiprocess import Monitor, RecordSink, WorkerContext, get_monitor

if TYPE_CHECKING:
    from ._impl import Pipeline

_log = get_logger(__name__)

type ProfileFormat = Literal["csv", "chrome"]
"""
Supported output formats for :class:`PipelineProfiler`.
"""

_COMPRESSION_SUFFIXES = frozenset({".gz", ".xz", ".zst", ".zstd", ".bz2"})


def _detect_profile_format(path: Path) -> ProfileFormat:
    """
    Infer the profile format from a file path, stripping compression suffixes.
    """
    suffixes = [s.lower() for s in path.suffixes]
    while suffixes and suffixes[-1] in _COMPRESSION_SUFFIXES:
        suffixes.pop()
    if suffixes and suffixes[-1] == ".json":
        return "chrome"
    return "csv"


@dataclass(slots=True)
class StageSpan:
    """
    Timing span for a single component execution within a pipeline run.
    """

    name: str
    start_ns: int
    end_ns: int

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass(slots=True)
class RunProfile:
    """
    Recorded profiling information for a single pipeline execution.
    """

    start_ns: int
    end_ns: int
    pid: int
    tid: int
    process_name: str
    thread_name: str
    spans: list[StageSpan]


type ProfileRecord = RunProfile | Mapping[str, float]


class ProfileSink(RecordSink[ProfileRecord], Protocol):
    """
    Interface for recording pipeline run profiling information.
    """

    def multiprocess(self) -> ProfileSink:
        """
        Obtain a version of this sink that can be shared across processes.
        """
        ...

    def run_profiler(self) -> RunProfiler:
        """
        Get a profiler for a single run using this sink.
        """
        ...


class PipelineProfiler:
    """
    Collect pipeline run statistics for profiling pipeline executions.

    Supports both tabular CSV output (one row per pipeline run with component
    durations in nanoseconds) and `Chrome Trace Event Format`_ JSON output
    (compatible with `Perfetto`_ and ``chrome://tracing``, with timestamps and
    durations in microseconds).

    .. _Chrome Trace Event Format: https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/preview
    .. _Perfetto: https://ui.perfetto.dev/

    Args:
        pipeline:
            The pipeline to be profiled.
        file:
            The destination file path. Compression extensions supported by
            :func:`~lenskit.data.xopen` (such as ``.gz``, ``.xz``, ``.zst``)
            are handled automatically.
        format:
            The output format (``"csv"`` or ``"chrome"``). If ``None``, the
            format is inferred from ``file``: ``.json`` (including compressed
            variants such as ``.json.gz``) selects ``"chrome"``, and all other
            paths default to ``"csv"``.

    Raises:
        ValueError:
            If ``format`` is not a supported profile format.
    """

    format: ProfileFormat
    stages: list[str]
    writer: DictWriter[str] | None
    output: TextIO
    sink_id: UUID
    _pipeline_name: str | None
    _origin_ns: int
    _event_count: int
    _seen_pids: set[int]
    _seen_threads: set[tuple[int, int]]
    _lock: Lock
    _closed: bool
    _monitor: Monitor | None = None

    def __init__(
        self,
        pipeline: Pipeline,
        file: Path | PathLike[str] | str,
        *,
        format: ProfileFormat | None = None,
    ):
        path = Path(file)
        if format is None:
            resolved_format: ProfileFormat = _detect_profile_format(path)
        elif format in ("csv", "chrome"):
            resolved_format = format
        else:
            raise ValueError(f"unsupported profile format: {format!r}")

        self.format = resolved_format
        self.sink_id = uuid4()
        self._pipeline_name = pipeline.name
        self._origin_ns = perf_counter_ns()
        self._event_count = 0
        self._seen_pids = set()
        self._seen_threads = set()
        self._lock = Lock()
        self._closed = False
        self.stages = list(pipeline.component_names())
        self.output = xopen(path, "wt")

        _log.debug("starting pipeline profiler %s (format=%s)", self.sink_id, self.format)
        if self.format == "csv":
            self.writer = DictWriter(self.output, self.stages)
            self.writer.writeheader()
        else:
            self.writer = None
            self.output.write('{"traceEvents": [\n')

    def set_stages(self, stages: list[str]) -> None:
        """
        Update the list of pipeline component stages for CSV output.
        """
        self.stages = list(stages)
        if self.format == "csv" and not self._closed:
            with self._lock:
                self.writer = DictWriter(self.output, self.stages)
                self.writer.writeheader()

    def multiprocess(self) -> ProfileSink:
        _log.debug("registering profiler %s with monitor", self.sink_id)
        self._monitor = get_monitor()
        self._monitor.add_record_sink(self)
        return WorkerProfileSink(self.sink_id)

    def close(self) -> None:
        if self._closed:
            return

        if self._monitor is not None:
            _log.debug("waiting for monitor to quiesce")
            self._monitor.await_quiesce()
            self._monitor.remove_record_sink(self.sink_id)
            self._monitor = None

        with self._lock:
            if self._closed:  # pragma: nocover
                return
            self._closed = True
            if self.format == "chrome":
                if self._event_count > 0:
                    self.output.write("\n")
                self.output.write("]}\n")
            self.output.close()

    def record(self, record: ProfileRecord) -> None:
        with self._lock:
            if self._closed:
                return
            if self.format == "csv":
                assert self.writer is not None
                if isinstance(record, RunProfile):
                    row = {span.name: span.duration_ns for span in record.spans}
                    self.writer.writerow(row)
                else:
                    self.writer.writerow(record)
            else:
                if not isinstance(record, RunProfile):
                    raise TypeError("chrome trace format requires RunProfile records")
                self._record_chrome_run(record)

    def _record_chrome_run(self, record: RunProfile) -> None:
        if record.pid not in self._seen_pids:
            self._seen_pids.add(record.pid)
            self._write_trace_event(
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": record.pid,
                    "tid": 0,
                    "args": {"name": record.process_name},
                }
            )

        thread_key = (record.pid, record.tid)
        if thread_key not in self._seen_threads:
            self._seen_threads.add(thread_key)
            self._write_trace_event(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": record.pid,
                    "tid": record.tid,
                    "args": {"name": record.thread_name},
                }
            )

        origin_ns = self._origin_ns if record.start_ns >= self._origin_ns else 0
        run_args: dict[str, Any] = {}
        if self._pipeline_name is not None:
            run_args["pipeline"] = self._pipeline_name

        self._write_trace_event(
            {
                "name": "pipeline.run",
                "cat": "pipeline",
                "ph": "X",
                "ts": round((record.start_ns - origin_ns) / 1000.0, 3),
                "dur": round((record.end_ns - record.start_ns) / 1000.0, 3),
                "pid": record.pid,
                "tid": record.tid,
                "args": run_args,
            }
        )

        for span in record.spans:
            self._write_trace_event(
                {
                    "name": span.name,
                    "cat": "component",
                    "ph": "X",
                    "ts": round((span.start_ns - origin_ns) / 1000.0, 3),
                    "dur": round(span.duration_ns / 1000.0, 3),
                    "pid": record.pid,
                    "tid": record.tid,
                    "args": dict(run_args),
                }
            )

    def _write_trace_event(self, event: dict[str, Any]) -> None:
        if self._event_count > 0:
            self.output.write(",\n")
        self.output.write("  ")
        self.output.write(json.dumps(event))
        self._event_count += 1

    def run_profiler(self) -> RunProfiler:
        return RunProfiler(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@dataclass
class WorkerProfileSink:
    sink_id: UUID

    def multiprocess(self) -> ProfileSink:
        return self

    def record(self, record: ProfileRecord) -> None:
        ctx = WorkerContext.active()
        if ctx is not None:
            ctx.send_record(self.sink_id, record)

    def run_profiler(self) -> RunProfiler:
        return RunProfiler(self)


class RunProfiler:
    """
    Internal utility class for profiling a single pipeline run.
    """

    profiler: ProfileSink
    _start_ns: int
    _pid: int
    _tid: int
    _process_name: str
    _thread_name: str
    _spans: list[StageSpan]
    _active: dict[str, StageSpan]

    def __init__(self, profiler: ProfileSink):
        self.profiler = profiler
        self._start_ns = perf_counter_ns()
        self._pid = os.getpid()
        self._tid = threading.get_native_id()
        self._process_name = mp.current_process().name
        self._thread_name = threading.current_thread().name
        self._spans = []
        self._active = {}

    def start_stage(self, stage: str) -> None:
        span = StageSpan(name=stage, start_ns=perf_counter_ns(), end_ns=-1)
        self._spans.append(span)
        self._active[stage] = span

    def finish_stage(self, stage: str) -> None:
        now = perf_counter_ns()
        span = self._active.pop(stage)
        span.end_ns = max(now, span.start_ns)

    def finish_run(self) -> None:
        now = perf_counter_ns()
        completed = [s for s in self._spans if s.end_ns >= 0]
        last_stage_end = max((s.end_ns for s in completed), default=self._start_ns)
        end_ns = max(now, last_stage_end)
        self.profiler.record(
            RunProfile(
                start_ns=self._start_ns,
                end_ns=end_ns,
                pid=self._pid,
                tid=self._tid,
                process_name=self._process_name,
                thread_name=self._thread_name,
                spans=completed,
            )
        )
