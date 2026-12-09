# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from uuid import UUID

import numpy as np
import pyarrow as pa
from numpy.testing import assert_array_equal

import hypothesis.extra.numpy as nph
from hypothesis import given
from hypothesis import strategies as st
from pytest import mark, raises

from lenskit.data import id_array

INT_IDS = st.integers(min_value=np.iinfo("int64").min, max_value=np.iinfo("int64").max)


def test_empty_array():
    arr = id_array([])
    assert isinstance(arr, pa.Array)
    assert arr.type == pa.null()


def test_some_ints():
    arr = id_array([1, 2, 3])
    assert isinstance(arr, pa.Array)
    assert arr.type == pa.int32()
    assert np.all(arr.to_numpy() == [1, 2, 3])


def test_numpy_scalars():
    arr = id_array([np.int32(42)])
    assert isinstance(arr, pa.Array)
    assert pa.types.is_integer(arr.type)
    assert len(arr) == 1
    assert arr.to_pylist() == [42]


def test_arrow_scalars():
    arr = id_array([pa.scalar(42, type=pa.int32())])
    assert isinstance(arr, pa.Array)
    assert pa.types.is_integer(arr.type)
    assert len(arr) == 1
    assert arr.to_pylist() == [42]


def test_some_strings():
    arr = id_array(["foo", "bar"])
    assert isinstance(arr, pa.Array)
    assert arr.type == pa.string_view()
    assert arr.to_pylist() == ["foo", "bar"]


def test_mixed_int_string():
    arr = id_array([42, "ZELGO MER"])
    assert isinstance(arr, pa.Array)
    assert arr.type == pa.string_view()
    assert arr.to_pylist() == ["42", "ZELGO MER"]


def test_mixed_again():
    arr = id_array([42, "ZELGO MER", 78])
    assert isinstance(arr, pa.Array)
    assert arr.type == pa.string_view()
    assert arr.to_pylist() == ["42", "ZELGO MER", "78"]


def test_none_fails():
    with raises(ValueError):
        id_array([None])  # ty: ignore[invalid-argument-type]


def test_float_fails():
    with raises(TypeError):
        id_array([3.5])  # ty: ignore[invalid-argument-type]


@given(st.lists(INT_IDS, min_size=1))
def test_many_ints(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert pa.types.is_integer(arr.type)
    assert len(arr) == len(ids)
    assert arr.to_pylist() == ids


@given(st.lists(st.emails(), min_size=1))
def test_many_strings(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert pa.types.is_string_view(arr.type)
    assert len(arr) == len(ids)
    assert arr.to_pylist() == ids


@given(st.sets(st.one_of(INT_IDS, st.emails())))
def test_set(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert len(arr) == len(ids)
    if pa.types.is_integer(arr.type):
        assert arr.to_pylist() == list(ids)
    else:
        assert arr.to_pylist() == [str(i) for i in ids]


@given(st.lists(st.one_of(INT_IDS, st.emails())))
def test_generator(ids):
    arr = id_array(x for x in ids)
    assert isinstance(arr, pa.Array)
    assert len(arr) == len(ids)
    if pa.types.is_integer(arr.type):
        assert arr.to_pylist() == ids
    else:
        assert arr.to_pylist() == [str(i) for i in ids]


@given(nph.arrays(dtype=nph.integer_dtypes(endianness="="), shape=nph.array_shapes(max_dims=1)))
def test_numpy_arrays(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert pa.types.is_integer(arr.type)
    assert len(arr) == len(ids)
    assert_array_equal(arr.to_numpy(), ids)


@given(nph.arrays(dtype=nph.integer_dtypes(endianness="="), shape=nph.array_shapes(max_dims=1)))
def test_pyarrow_array(ids):
    arr = id_array(pa.array(ids))
    assert isinstance(arr, pa.Array)
    assert pa.types.is_integer(arr.type)
    assert len(arr) == len(ids)
    assert_array_equal(arr.to_numpy(), ids)


def test_numpy_reject_float():
    with raises(TypeError):
        id_array(np.ones(5))


def test_pyarrow_reject_float():
    with raises(TypeError):
        id_array(pa.array(np.ones(5)))


@given(st.lists(st.emails(), min_size=1))
def test_numpy_obj_arrays(ids):
    ids = np.asarray(ids, dtype=np.object_)
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert pa.types.is_string(arr.type)
    assert len(arr) == len(ids)
    assert_array_equal(arr.to_numpy(zero_copy_only=False), ids)


@given(st.lists(st.emails()))
def test_numpy_str_arrays(ids):
    ids = np.asarray(ids, dtype=np.str_)
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert pa.types.is_string(arr.type)
    assert len(arr) == len(ids)
    assert_array_equal(arr.to_numpy(zero_copy_only=False), ids)


@given(st.lists(st.uuids(), min_size=1))
def test_uuids(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert arr.type == pa.uuid()
    assert len(arr) == len(ids)
    assert arr.to_pylist() == ids


@given(st.lists(st.one_of(st.emails(), st.uuids()), min_size=1))
def test_mixed_string_uuid(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert len(arr) == len(ids)

    if all(isinstance(i, UUID) for i in ids):
        assert arr.type == pa.uuid()
        assert arr.to_pylist() == ids
    else:
        assert pa.types.is_string_view(arr.type)
        assert arr.to_pylist() == [str(i) for i in ids]


@given(st.lists(st.binary(max_size=32), min_size=1))
def test_binary_ids(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert len(arr) == len(ids)

    assert pa.types.is_binary_view(arr.type)
    assert arr.to_pylist() == ids


@given(st.lists(st.one_of(st.emails(), st.binary(max_size=32)), min_size=1))
def test_mixed_object_ids(ids):
    arr = id_array(ids)
    assert isinstance(arr, pa.Array)
    assert len(arr) == len(ids)

    for id1, id2 in zip(arr.to_pylist(), ids):
        if not isinstance(id1, bytes):
            id1 = str(id1).encode("utf8")
        if not isinstance(id2, bytes):
            id2 = str(id2).encode("utf8")
        assert id1 == id2
