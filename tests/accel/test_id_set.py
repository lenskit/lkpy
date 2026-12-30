# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import numpy as np
import pyarrow as pa

import hypothesis.strategies as st
from hypothesis import given
from pytest import mark, raises

from lenskit._accel import data as _data_accel

INT_TYPES = [
    pa.int8(),
    pa.int16(),
    pa.int32(),
    pa.int64(),
    pa.uint8(),
    pa.uint16(),
    pa.uint32(),
    pa.uint64(),
]
STRING_TYPES = [pa.string(), pa.large_string(), pa.string_view()]
BINARY_TYPES = [pa.binary(), pa.large_binary(), pa.binary_view()]


@mark.parametrize("dtype", INT_TYPES)
def test_integer_boundaries(dtype):
    info = np.iinfo(dtype.to_pandas_dtype())
    values = [info.min, 0, info.max]
    ids = _data_accel.IDSet()
    ids.add(pa.array(values[:2], type=dtype))
    ids.add(pa.array(values[1:] + values, type=dtype))
    contents = ids.id_array()
    assert contents.type == dtype
    assert len(ids) == len(set(values))
    assert len(contents) == len(ids)
    assert set(contents.to_pylist()) == set(values)


@mark.parametrize("dtype", STRING_TYPES)
def test_string_boundaries(dtype):
    values = ["", "a\0b", "é", "é", "🪐", "longer than an inline Arrow view"]
    ids = _data_accel.IDSet()
    # Include a slice, with a sentinel outside the visible logical range.
    ids.add(pa.array(["ignored"] + values, type=dtype).slice(1))
    ids.add(pa.array(values[::-1], type=dtype))
    assert len(ids) == len(values)
    assert len(ids.id_array()) == len(values)
    assert ids.id_array().type == dtype
    assert set(ids.id_array().to_pylist()) == set(values)


@mark.parametrize("dtype", BINARY_TYPES)
def test_binary_boundaries(dtype):
    values = [b"", b"\x00", b"\xff\xfe", b"x\0y", bytes(range(256))]
    ids = _data_accel.IDSet()
    ids.add(pa.array(values, type=dtype))
    ids.add(pa.array([b"ignored"] + values, type=dtype).slice(1))
    assert len(ids) == len(values)
    assert len(ids.id_array()) == len(values)
    assert ids.id_array().type == dtype
    assert set(ids.id_array().to_pylist()) == set(values)


@mark.parametrize("width", [0, 1, 16])
def test_fixed_size_binary(width):
    dtype = pa.binary(width)
    values = [bytes(width), b"\xff" * width, bytes(width)]
    ids = _data_accel.IDSet()
    ids.add(pa.array(values[:1], type=dtype))
    ids.add(pa.array(values[1:], type=dtype))
    assert ids.id_array().type == dtype
    assert len(ids) == len(set(values))
    assert len(ids.id_array()) == len(ids)
    assert set(ids.id_array().to_pylist()) == set(values)


def test_sliced_integer_array():
    ids = _data_accel.IDSet()
    arr = pa.array([1000, 1, 5, 1, 1001], type=pa.int64()).slice(1, 3)
    ids.add(arr)
    assert len(ids) == 2
    assert set(ids.id_array().to_pylist()) == {1, 5}


def test_empty_and_incremental():
    ids = _data_accel.IDSet()
    assert len(ids) == 0
    assert len(ids.id_array()) == 0

    ids.add(pa.array([], type=pa.null()))
    ids.add(pa.array([], type=pa.string()))
    assert ids.id_array().type == pa.null()
    assert len(ids) == 0
    ids.add(pa.array([4, 4, 7], type=pa.int32()))
    before = ids.id_array()
    ids.add(pa.array([], type=pa.int32()))
    ids.add(pa.array([], type=pa.null()))
    assert len(ids) == 2
    ids.add(pa.array([4, 8], type=pa.int32()))
    assert len(ids) == 3
    assert set(ids.id_array().to_pylist()) == {4, 7, 8}
    assert set(before.to_pylist()) == {4, 7}


@mark.parametrize("dtype", [pa.int64(), pa.string(), pa.binary()])
def test_reject_null_without_mutation(dtype):
    ids = _data_accel.IDSet()
    values = {
        pa.int64(): [1, 2, 3],
        pa.string(): ["a", "b", "c"],
        pa.binary(): [b"a", b"b", b"c"],
    }[dtype]
    ids.add(pa.array(values[:1], type=dtype))
    with raises((ValueError, TypeError)):
        ids.add(pa.array([values[1], None, values[2]], type=dtype))
    assert set(ids.id_array().to_pylist()) == {values[0]}
    ids.add(pa.array(values[1:], type=dtype))
    assert len(ids) == 3


def test_initial_null_failure_leaves_type_unset():
    ids = _data_accel.IDSet()
    with raises((ValueError, TypeError)):
        ids.add(pa.nulls(1))
    with raises((ValueError, TypeError)):
        ids.add(pa.array([None], type=pa.string()))
    assert ids.id_array().type == pa.null()
    ids.add(pa.array([None, 5, 5, None], type=pa.int32()).slice(1, 2))
    assert len(ids) == 1
    assert ids.id_array().to_pylist() == [5]


def test_reject_type_mismatch_without_mutation():
    ids = _data_accel.IDSet()
    ids.add(pa.array([1, 2], type=pa.int8()))
    with raises((ValueError, TypeError)):
        ids.add(pa.array(["2", "3"]))
    with raises(TypeError):
        ids.add(pa.array([2, 400], type=pa.int32()))
    assert set(ids.id_array().to_pylist()) == {1, 2}
    ids.add(pa.array([2, 3], type=pa.int8()))
    assert len(ids) == 3


def test_reject_unsupported_dtype_without_mutation():
    ids = _data_accel.IDSet()
    with raises((ValueError, TypeError)):
        ids.add(pa.array([1.0, 2.0]))
    assert len(ids) == 0
    ids.add(pa.array([1, 2], type=pa.uint16()))
    assert ids.id_array().type == pa.uint16()
    assert len(ids) == 2


@given(st.sampled_from(INT_TYPES), st.data())
def test_incremental_integer_against_set(dtype, data):
    info = np.iinfo(dtype.to_pandas_dtype())
    batches = data.draw(
        st.lists(st.lists(st.integers(info.min, info.max), max_size=64), max_size=10)
    )
    ids = _data_accel.IDSet()
    expected = set()
    for batch in batches:
        ids.add(pa.array(batch, type=dtype))
        expected.update(batch)
        assert len(ids) == len(expected)
    assert set(ids.id_array().to_pylist()) == expected


@given(
    st.sampled_from(STRING_TYPES),
    st.lists(st.lists(st.text(max_size=64), max_size=32), max_size=10),
)
def test_incremental_strings_against_set(dtype, batches):
    ids = _data_accel.IDSet()
    expected = set()
    for batch in batches:
        ids.add(pa.array(batch, type=dtype))
        expected.update(batch)
        assert len(ids) == len(expected)
    assert set(ids.id_array().to_pylist()) == expected


@given(
    st.sampled_from(BINARY_TYPES),
    st.lists(st.lists(st.binary(max_size=64), max_size=32), max_size=10),
)
def test_incremental_binary_against_set(dtype, batches):
    ids = _data_accel.IDSet()
    expected = set()
    for batch in batches:
        ids.add(pa.array(batch, type=dtype))
        expected.update(batch)
        assert len(ids) == len(expected)
    assert set(ids.id_array().to_pylist()) == expected


def test_reentrant_reads_during_arrow_import():
    ids = _data_accel.IDSet()
    ids.add(pa.array([1]))

    class ReentrantArray:
        def __arrow_c_array__(self, requested_schema=None):
            # The set is borrowed for mutation until the import finishes.
            with raises(RuntimeError, match="borrow"):
                len(ids)
            with raises(RuntimeError, match="borrow"):
                ids.id_array()
            return pa.array([1, 2]).__arrow_c_array__(requested_schema)

    ids.add(ReentrantArray())
    assert len(ids) == 2
    assert set(ids.id_array().to_pylist()) == {1, 2}


@mark.parametrize("first, other", [("a", b"a"), (b"a", "a")])
def test_reject_mixed_text_and_bytes_without_mutation(first, other):
    ids = _data_accel.IDSet()
    ids.add(pa.array([first]))
    with raises(TypeError, match="incompatible ID type"):
        ids.add(pa.array([other]))
    assert ids.id_array().to_pylist() == [first]
    ids.add(pa.array([first, first + first]))
    assert set(ids.id_array().to_pylist()) == {first, first + first}
