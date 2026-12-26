# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import numpy as np
import pyarrow as pa

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lenskit.data import ItemList
from lenskit.metrics import MeasurementCollector, UniqueItemCount
from lenskit.testing import demo_recs, ml_ratings


def test_recs(demo_recs):
    split, recs = demo_recs

    mc = MeasurementCollector()
    mc.add_metric(UniqueItemCount())

    metrics = mc.measure_run(recs, split.test)
    scores = metrics.summary_metrics
    assert "UniqueItemCount" in scores

    items = {i for il in recs.lists() for i in il.ids()}
    assert scores["UniqueItemCount"] == len(items)


def test_unique_arrow_measurement():
    metric = UniqueItemCount()
    recs = ItemList([3, 1, 3])
    result = metric.measure_list(recs, recs)
    assert result is recs.ids(format="arrow")
    assert metric.extract_list_metrics(result) is None


def test_unique_incremental():
    metric = UniqueItemCount()
    acc = metric.create_accumulator()
    acc.add([])
    assert acc.accumulate() == 0
    acc.add(np.array([1, 2, 1], dtype=np.int16))
    assert acc.accumulate() == 2
    acc.add(pa.chunked_array([[2], [], [3, 1]]))
    assert acc.accumulate() == 3
    assert acc.accumulate() == 3
    assert metric.create_accumulator().accumulate() == 0


def test_unique_integer_widths():
    acc = UniqueItemCount().create_accumulator()
    for bits in (8, 16, 32, 64):
        acc.add(np.array([0, 1, -1], dtype=f"int{bits}"))
        acc.add(np.array([0, 1], dtype=f"uint{bits}"))
    acc.add(pa.array([2**64 - 1, 2**63, 1], type=pa.uint64()))
    acc.add(pa.array([-(2**63), 2**63 - 1], type=pa.int64()))
    assert acc.accumulate() == 7


def test_unique_strings_and_bytes():
    acc = UniqueItemCount().create_accumulator()
    for dtype in (pa.string(), pa.large_string(), pa.string_view()):
        acc.add(pa.array(["ignored", "", "é", "a\0b", "é"], type=dtype).slice(1))
    for dtype in (pa.binary(), pa.large_binary(), pa.binary_view()):
        acc.add(pa.array([b"", "é".encode(), b"a\0b", b"\xff"], type=dtype))
    acc.add(pa.array([b"a\0b", b"xyz"], type=pa.binary(3)))
    assert acc.accumulate() == 8


def test_unique_invalid_ids():
    acc = UniqueItemCount().create_accumulator()
    acc.add([1])
    with pytest.raises(ValueError, match="null"):
        acc.add(pa.array([2, None]))
    with pytest.raises(TypeError, match="unsupported"):
        acc.add(pa.array([1.5]))
    assert acc.accumulate() == 1


@given(st.lists(st.lists(st.integers(-(2**63), 2**63 - 1))))
def test_unique_matches_set(batches):
    acc = UniqueItemCount().create_accumulator()
    seen = set()
    for batch in batches:
        acc.add(pa.array(batch, type=pa.int64()))
        seen.update(batch)
        assert acc.accumulate() == len(seen)


def test_unique_mixed_python_values():
    acc = UniqueItemCount().create_accumulator()
    acc.add([1, "1", b"1", 2**64 - 1, -1])
    acc.add(pa.array([2**64 - 1], type=pa.uint64()))
    acc.add(np.array([b"1", b"2"]))
    acc.add(np.array(["1", "2"]))
    assert acc.accumulate() == 7


def test_unique_collector_summary():
    collector = MeasurementCollector()
    collector.add_metric(UniqueItemCount())
    for i, ids in enumerate(([], [1, 2], [2, 3], [])):
        collector.add_list_measurement(ItemList(ids), ItemList([]), user=i)
    assert collector.summary_metrics()["UniqueItemCount"] == 3
    assert "UniqueItemCount" not in collector.list_metrics()
    assert collector.empty_copy().summary_metrics()["UniqueItemCount"] == 0


@pytest.mark.parametrize("width", [1, 63, 64])
def test_unique_short_lists(width):
    acc = UniqueItemCount().create_accumulator()
    for i in range(70):
        acc.add(pa.array(range(i, i + width)))
    assert acc.accumulate() == width + 69
    assert acc.accumulate() == width + 69
    acc.add(pa.array([0, -1]))
    assert acc.accumulate() == width + 70


def test_unique_pending_lists():
    acc = UniqueItemCount().create_accumulator()
    for ids in (["a"], ["b"], [b"a"], [b"b"], [1], [2]):
        acc.add(pa.array(ids))
    with pytest.raises(ValueError, match="null"):
        acc.add(pa.array([3, None]))
    assert acc.accumulate() == 6
