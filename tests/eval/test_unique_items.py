# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from uuid import UUID

import numpy as np
import pyarrow as pa

import hypothesis.strategies as st
from hypothesis import given
from pytest import mark, raises

from lenskit.data import ItemList, Vocabulary
from lenskit.metrics import MeasurementCollector, UniqueItemCount
from lenskit.metrics.basic import UniqueItemAccumulator


def test_arrow_intermediate():
    metric = UniqueItemCount()
    items = ItemList(pa.array([1, 4, 1], type=pa.uint8()))
    intermediate = metric.measure_list(items, ItemList([99]))
    assert isinstance(intermediate, pa.Array)
    assert intermediate.type == pa.uint8()
    assert intermediate.to_pylist() == [1, 4, 1]
    assert metric.extract_list_metrics(intermediate) is None
    acc = metric.create_accumulator()
    acc.add(intermediate)
    assert acc.accumulate() == 2


@mark.parametrize(
    "batches",
    [
        [pa.array([0, 127, -128], type=pa.int8()), pa.array([0, 127, 1000], type=pa.int64())],
        [pa.array([0, -1], type=pa.int64()), pa.array([0, 2**64 - 1], type=pa.uint64())],
        [pa.array(["0", "shared"]), pa.array([b"0", b"shared"]), pa.array([0], type=pa.int8())],
        [pa.array([b"a", b"b"]), pa.array([b"b", b"c"], type=pa.large_binary())],
        [pa.array(["a", "b"]), pa.array(["b", "c"], type=pa.large_string())],
    ],
)
def test_mixed_itemlists(batches):
    metric = UniqueItemCount()
    acc = metric.create_accumulator()
    expected = set()
    for batch in batches:
        recs = ItemList(batch)
        # Compare with the existing implementation's set of NumPy scalar IDs.
        expected.update(recs.ids())
        acc.add(metric.measure_list(recs, ItemList([999])))
        assert acc.accumulate() == len(expected)


def test_cached_mixed_binary_object_ids_preserve_python_equality():
    metric = UniqueItemCount()
    acc = metric.create_accumulator()
    # Arrow infers binary and normalizes "a" to b"a", while ItemList keeps
    # the original NumPy cache. The metric previously counted them separately.
    batches = [
        ItemList(np.array(["a", b"a", "a"], dtype=object)),
        ItemList(pa.array([b"a", b"b"], type=pa.binary())),
        ItemList(["a", "b"]),
    ]
    expected = set()
    for recs in batches:
        expected.update(recs.ids())
        acc.add(metric.measure_list(recs, ItemList()))
        assert acc.accumulate() == len(expected)
    assert expected == {"a", b"a", "b", b"b"}


@mark.parametrize("warm", [False, True])
def test_ordinary_arrow_binary_cache_control(warm):
    metric = UniqueItemCount()
    arr = pa.array([b"a", b"a\x00", b"\xff", b"a"], type=pa.binary())
    recs = ItemList(arr)
    if warm:
        recs.ids()
    intermediate = metric.measure_list(recs, ItemList())
    if not warm:
        # Do not convert the usual uncached Arrow input through NumPy.
        assert isinstance(intermediate, pa.Array)
        assert intermediate.type == pa.binary()
    acc = metric.create_accumulator()
    acc.add(intermediate)
    assert acc.accumulate() == 3
    acc.add(metric.measure_list(ItemList(pa.array([b"a", b"\x00"])), ItemList()))
    assert acc.accumulate() == 4


def test_direct_uuid_extension_and_binary_bytes():
    one = UUID("12345678-1234-5678-9abc-def012345678")
    two = UUID("87654321-4321-8765-cba9-876543210fed")
    acc = UniqueItemAccumulator()
    acc.add(pa.array([one.bytes], type=pa.binary(16)))
    acc.add(pa.array([one, two, one], type=pa.uuid()))
    assert acc.accumulate() == 2
    acc.add(pa.array([two.bytes], type=pa.binary()))
    assert acc.accumulate() == 2


def test_empty_itemlists_and_collector_reset():
    collector = MeasurementCollector()
    collector.add_metric(UniqueItemCount())
    collector.add_list_measurement(ItemList(), ItemList([1, 2]), user="empty")
    assert collector.summary_metrics()["UniqueItemCount"] == 0
    collector.add_list_measurement(ItemList([3, 3, 5]), ItemList([8]), user="first")
    collector.add_list_measurement(ItemList([5, 7]), ItemList(), user="second")
    assert collector.summary_metrics()["UniqueItemCount"] == 3
    assert "UniqueItemCount" not in collector.list_metrics().columns

    collector.reset()
    collector.add_list_measurement(ItemList(["a"]), ItemList(), user="reset")
    assert collector.summary_metrics()["UniqueItemCount"] == 1


def test_independent_accumulators():
    metric = UniqueItemCount()
    first = metric.create_accumulator()
    second = metric.create_accumulator()
    first.add(metric.measure_list(ItemList([1, 1, 2]), ItemList()))
    assert first.accumulate() == 2
    assert second.accumulate() == 0
    second.add(metric.measure_list(ItemList(["a"]), ItemList()))
    assert second.accumulate() == 1
    assert first.accumulate() == 2


def test_vocabulary_backed_lists():
    metric = UniqueItemCount()
    vocab = Vocabulary(["alpha", "beta", "gamma"])
    recs = ItemList(item_nums=np.array([0, 2, 2]), vocabulary=vocab)
    acc = metric.create_accumulator()
    acc.add(metric.measure_list(recs, ItemList()))
    assert acc.accumulate() == 2


def test_invalid_arrow_values_leave_accumulator_unchanged():
    metric = UniqueItemCount()
    acc = metric.create_accumulator()
    acc.add(metric.measure_list(ItemList([1, 2]), ItemList()))
    invalid = ItemList(pa.array([3, None, 4], type=pa.int64()))
    with raises(ValueError):
        acc.add(metric.measure_list(invalid, ItemList()))
    assert acc.accumulate() == 2

    # Once mixed IDs have been encountered, null IDs must still be rejected.
    acc.add(metric.measure_list(ItemList(["1"]), ItemList()))
    with raises(ValueError):
        acc.add(metric.measure_list(invalid, ItemList()))
    assert acc.accumulate() == 3
    acc.add(metric.measure_list(ItemList([3, 4]), ItemList()))
    assert acc.accumulate() == 5


def test_accumulator_accepts_chunked_values():
    acc = UniqueItemAccumulator()
    acc.add(pa.array([1, 2], type=pa.int64()))
    acc.add(pa.chunked_array([[2, 3], [4, 1]], type=pa.int64()))
    acc.add(pa.array([4, 5], type=pa.int64()))
    assert acc.accumulate() == 5


def test_accumulator_accepts_legacy_sequence_values():
    acc = UniqueItemAccumulator()
    acc.add([1, 2, 1])
    acc.add(np.array([2, 3], dtype=np.int16))
    # Equal-looking text and bytes are not integer IDs.
    acc.add(["2", "3"])
    acc.add([b"2", b"3"])
    assert acc.accumulate() == 7
    acc.add([1, "1", b"1"])
    assert acc.accumulate() == 9


@given(st.lists(st.lists(st.integers(-(2**63), 2**63 - 1), max_size=32), max_size=10))
def test_unique_items_against_python_set(batches):
    metric = UniqueItemCount()
    acc = metric.create_accumulator()
    expected = set()
    for batch in batches:
        recs = ItemList(pa.array(batch, type=pa.int64()))
        expected.update(batch)
        acc.add(metric.measure_list(recs, ItemList()))
        assert acc.accumulate() == len(expected)
    assert acc.accumulate() == len(expected)


@given(
    st.lists(
        st.one_of(
            st.tuples(st.just(pa.int8()), st.lists(st.integers(-128, 127), max_size=16)),
            st.tuples(st.just(pa.uint64()), st.lists(st.integers(0, 2**64 - 1), max_size=16)),
            st.tuples(st.just(pa.string()), st.lists(st.text(max_size=16), max_size=16)),
            st.tuples(st.just(pa.large_string()), st.lists(st.text(max_size=16), max_size=16)),
            st.tuples(st.just(pa.binary()), st.lists(st.binary(max_size=16), max_size=16)),
        ),
        max_size=10,
    )
)
def test_mixed_unique_items_against_python_set(batches):
    metric = UniqueItemCount()
    acc = metric.create_accumulator()
    expected = set()
    for dtype, batch in batches:
        recs = ItemList(pa.array(batch, type=dtype))
        expected.update(batch)
        acc.add(metric.measure_list(recs, ItemList()))
        assert acc.accumulate() == len(expected)
