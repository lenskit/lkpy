# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from numpy.testing import assert_array_equal, assert_equal

import hypothesis.extra.numpy as nph
import hypothesis.strategies as st
from hypothesis import assume, given
from pytest import mark, raises

from lenskit.data import id_array
from lenskit.data._arrow import SequenceExtent
from lenskit.data._ixarray import IndexedArray
from lenskit.testing import integer_ids

ID_LISTS = st.one_of(
    nph.arrays(
        nph.integer_dtypes(endianness="=", sizes=(16, 32, 64)),
        shape=nph.array_shapes(max_dims=1),
        unique=True,
    ),
    st.lists(st.text(max_size=30), unique=True, max_size=50),
)


@st.composite
def indexed_arrays(draw: st.DrawFn, finite: bool = True) -> IndexedArray:
    """
    Strategy for drawing indexed arrays.
    """
    ids = draw(ID_LISTS, label="ids")
    values = draw(
        nph.arrays(
            st.one_of(
                nph.integer_dtypes(endianness="=", sizes=(16, 32, 64)),
                nph.floating_dtypes(endianness="=", sizes=(32, 64)),
            ),
            shape=len(ids),
            elements={"allow_nan": not finite, "allow_infinity": not finite},
        ),
        label="values",
    )
    return IndexedArray(ids, values)


def test_empty_array():
    a = IndexedArray([], [])
    assert len(a) == 0


def test_simple_array():
    a = IndexedArray(["a"], [1])
    assert len(a) == 1
    assert a[0] == 1
    assert a.get("a") == 1


@mark.parametrize("ids", [[], [42], [30, 10, 20], ["c", "a", "b"]])
def test_create(ids):
    values = np.arange(len(ids), dtype=np.float64)
    array = IndexedArray(ids, values)

    assert len(array) == len(ids)
    assert isinstance(array.ids(), np.ndarray)
    assert_array_equal(array.ids(), ids)
    assert isinstance(array.values(), np.ndarray)
    assert_array_equal(array.values(), values)


@mark.parametrize("id_format", ["list", "numpy", "arrow", "pandas"])
@mark.parametrize("value_format", ["list", "numpy", "arrow", "torch"])
@given(ids=ID_LISTS, data=st.data())
def test_input_formats(ids, data, id_format, value_format):
    values = data.draw(
        st.lists(st.integers(-(2**31), 2**31 - 1), min_size=len(ids), max_size=len(ids)),
        label="values",
    )

    ids = id_array(ids)
    if id_format == "list":
        id_input = ids.to_pylist()
    elif id_format == "numpy":
        id_input = ids.to_numpy(zero_copy_only=False)
    elif id_format == "arrow":
        id_input = ids
    elif id_format == "pandas":
        id_input = pd.Index(ids.to_numpy(zero_copy_only=False))

    value_input = values
    if value_format == "numpy":
        value_input = np.asarray(values, dtype=np.int64)
    elif value_format == "arrow":
        value_input = pa.array(values, type=pa.int64())
    elif value_format == "torch":
        value_input = torch.tensor(values, dtype=torch.int64)

    array = IndexedArray(id_input, value_input)

    assert len(array) == len(ids)
    assert np.all(array.ids() == np.asarray(ids))
    assert_array_equal(array.values(), values)


@mark.parametrize("format", ["numpy", "arrow", "torch"])
def test_value_formats(format):
    array = IndexedArray([30, 10, 20], np.array([1.5, -2.0, 3.25], dtype=np.float64))

    if format == "torch":
        values = array.values(format="torch", device="cpu")
        assert isinstance(values, torch.Tensor)
        assert values.device.type == "cpu"
        assert values.dtype == torch.float64
        values = values.numpy()
    elif format == "arrow":
        values = array.values(format="arrow")
        assert isinstance(values, pa.Array)
        assert values.type == pa.float64()
        values = values.to_numpy()
    else:
        values = array.values(format="numpy")
        assert isinstance(values, np.ndarray)
        assert values.dtype == np.float64

    assert_array_equal(values, [1.5, -2.0, 3.25])


@mark.parametrize("ids", [[30, 10, 20], ["c", "a", "b"]])
def test_arrow_ids(ids):
    array = IndexedArray(ids, [1, 2, 3])

    result = array.ids(format="arrow")
    assert isinstance(result, pa.Array)
    assert result.to_pylist() == ids


@given(ids=ID_LISTS)
def test_default_null_values(ids):
    array = IndexedArray(ids)

    assert len(array) == len(ids)
    assert np.all(array.ids(format="arrow").to_pylist() == ids)
    values = array.values(format="arrow")
    assert isinstance(values, pa.Array)
    assert values.to_pylist() == [None] * len(ids)


@mark.parametrize("values", [[None, 2.5, None], pa.array([None, 2.5, None])])
def test_nullable_values(values):
    array = IndexedArray([30, 10, 20], values)

    assert_array_equal(array.ids(), [30, 10, 20])
    assert array.values(format="arrow").null_count == 2
    assert array.values(format="arrow").to_pylist() == [None, 2.5, None]


def test_from_series():
    series = pd.Series([1.5, np.nan, 3.0], index=[30, 10, 20], name="scores")
    array = IndexedArray(series)

    assert len(array) == len(series)
    assert_array_equal(array.ids(), series.index)
    assert array.values(format="arrow").null_count == 1
    assert array.values(format="arrow").to_pylist() == [1.5, None, 3.0]


def test_reuse_index():
    original = IndexedArray([30, 10, 20], [1, 2, 3])
    array = IndexedArray(original, [4, 5, 6])

    assert np.all(array.ids() == [30, 10, 20])
    assert_array_equal(array.values(), [4, 5, 6])
    assert_array_equal(original.values(), [1, 2, 3])


@mark.parametrize("ids, values", [([], [1]), ([10], []), ([10, 20], [1])])
def test_mismatched_lengths(ids, values):
    with raises(ValueError, match="same length"):
        IndexedArray(ids, values)


@mark.parametrize("ids", [[10, 10], ["a", "a"]])
def test_duplicate_ids(ids):
    with raises(ValueError):
        IndexedArray(ids, [1, 2])


@mark.parametrize("ids", [[10, None], ["a", None]])
def test_null_ids(ids):
    with raises(ValueError):
        IndexedArray(ids, [1, 2])


@given(array=indexed_arrays(), data=st.data())
def test_slice(array: IndexedArray, data: st.DataObject):
    index = data.draw(st.slices(len(array)), label="slice")
    # steps within bounds
    assume(index.step is None or index.step == 1)
    # positive slices
    assume(SequenceExtent.from_slice(index, len(array)).length >= 0)

    subset = array[index]

    assert isinstance(subset, IndexedArray)
    assert_array_equal(subset.ids(), np.asarray(array.ids())[index])
    assert_array_equal(subset.values(), array.values()[index])


@given(array=indexed_arrays(), data=st.data())
def test_mask(array, data):
    mask = np.array(
        data.draw(st.lists(st.booleans(), min_size=len(array), max_size=len(array)), label="mask"),
        dtype=np.bool_,
    )

    subset = array[mask]

    assert isinstance(subset, IndexedArray)
    assert_array_equal(subset.ids(), np.asarray(array.ids())[mask])
    assert_array_equal(subset.values(), array.values()[mask])
    assert len(subset) == np.sum(mask)


@given(array=indexed_arrays(), data=st.data())
def test_position_index(array, data):
    positions = (
        st.lists(st.integers(0, len(array) - 1), unique=True, max_size=len(array))
        if array
        else st.just([])
    )
    index = np.array(data.draw(positions, label="positions"), dtype=np.int64)

    subset = array[index]

    assert isinstance(subset, IndexedArray)
    assert_array_equal(subset.ids(), np.asarray(array.ids())[index])
    assert_array_equal(subset.values(), array.values()[index])
    assert len(subset) == len(index)


@mark.parametrize("missing", [None, "error", "null"])
@given(array=indexed_arrays(), data=st.data())
def test_align_id_subset(array: IndexedArray, data, missing):
    ids = array.ids(format="arrow").to_pylist()
    keep = data.draw(st.permutations(ids), label="keep")
    size = data.draw(st.integers(0, len(ids)), label="subset size")
    keep = keep[:size]

    aligned = array.align(keep, missing=missing)

    assert isinstance(aligned, IndexedArray)
    assert len(aligned) == len(keep)
    assert all(i1 == i2 for (i1, i2) in zip(aligned.ids(), keep))
    old_pos = [array.get_index(id) for id in keep]
    assert_array_equal(aligned.values(), array.values()[old_pos])


def test_align_nullable_values():
    array = IndexedArray([30, 10, 20], pa.array([1.5, None, 3.0]))

    aligned = array.align([20, 10, 30])

    assert np.all(aligned.ids() == [20, 10, 30])
    assert aligned.values(format="arrow").to_pylist() == [3.0, None, 1.5]


@mark.parametrize("ids", [[30, 10, 20], ["c", "a", "b"]])
@mark.parametrize("value_format", ["list", "numpy", "arrow", "torch"])
def test_get(ids, value_format):
    values = [1.5, -2.0, 3.25]
    if value_format == "numpy":
        values = np.asarray(values)
    elif value_format == "arrow":
        values = pa.array(values)
    elif value_format == "torch":
        values = torch.tensor(values, dtype=torch.float64)
    array = IndexedArray(ids, values)

    for id, expected in zip(ids, [1.5, -2.0, 3.25]):
        assert array.get(id) == expected


@mark.parametrize("values", [[True, False], ["first", "second"], [None, None]])
def test_get_value_types(values):
    array = IndexedArray([20, 10], pa.array(values))

    assert array.get(20) == values[0]
    assert array.get(10) == values[1]


@given(array=indexed_arrays(finite=True))
def test_get_value_many(array):
    for id, expected in zip(
        array.ids(format="arrow").to_pylist(),
        array.values(format="arrow").to_pylist(),
    ):
        assert array.get(id) == expected


@mark.parametrize("ids, unknown", [([30, 10, 20], 0), (["c", "a", "b"], "missing")])
def test_get_missing_id(ids, unknown):
    array = IndexedArray(ids, [1, 2, 3])

    with raises(KeyError):
        array.get(unknown)


@mark.parametrize("missing", [None, "null"])
def test_align_missing_nulls(missing):
    array = IndexedArray([30, 10, 20], pa.array([1.5, None, 3.0]))

    aligned = array.align([40, 20, 10, 50, 30], missing=missing)

    assert_array_equal(aligned.ids(), [40, 20, 10, 50, 30])
    assert aligned.values(format="arrow").to_pylist() == [None, 3.0, None, None, 1.5]


@mark.parametrize("fill", [0.0, -9.5])
def test_align_fill_preserves_existing_nulls(fill):
    array = IndexedArray([30, 10, 20], pa.array([1.5, None, 3.0]))
    assert array.values(format="arrow").null_count == 1

    aligned = array.align([40, 20, 10, 50, 30], fill=fill)

    assert_array_equal(aligned.ids(), [40, 20, 10, 50, 30])
    assert aligned.values(format="arrow").to_pylist() == [fill, 3.0, None, fill, 1.5]
    assert array.values(format="arrow").to_pylist() == [1.5, None, 3.0]


def test_align_missing_error():
    array = IndexedArray([30, 10, 20], [1, 2, 3])

    with raises(KeyError):
        array.align([20, 40, 10], missing="error")


@given(array=indexed_arrays(), data=st.data())
def test_align_many_null(array: IndexedArray, data):
    "Test many arrays with null fill-in."
    mask = data.draw(nph.arrays(np.bool_, len(array)))
    subset: IndexedArray = array[mask]

    a2 = subset.align(array.ids(), missing="null")
    assert len(a2) == len(array)
    assert np.all(a2.ids() == array.ids())
    assert np.all(a2.values()[mask] == array.values()[mask])
    assert a2.values(format="arrow").null_count == np.sum(~mask)


@given(array=indexed_arrays(), data=st.data())
def test_align_permuted_many_null(array: IndexedArray, data):
    "Test many arrays with null fill-in."
    mask = data.draw(nph.arrays(np.bool_, len(array)))
    subset: IndexedArray = array[mask]
    kept_ids = set(subset.ids(format="arrow").to_pylist())

    ids = data.draw(st.permutations(array.ids(format="arrow").to_pylist()))
    a2 = subset.align(ids, missing="null")
    assert len(a2) == len(array)
    assert all(i1 == i2 for (i1, i2) in zip(a2.ids(), ids))

    for id in ids:
        if id in kept_ids:
            assert a2.get(id) == array.get(id)
        else:
            assert a2.get(id) is None

    assert a2.values(format="arrow").null_count == np.sum(~mask)


@given(array=indexed_arrays(), data=st.data())
def test_align_many_fill(array: IndexedArray, data):
    "Test many arrays with fill-in."
    mask = data.draw(nph.arrays(np.bool_, len(array)))
    subset: IndexedArray = array[mask]

    a2 = subset.align(array.ids(), fill=42)
    assert len(a2) == len(array)
    assert np.all(a2.ids() == array.ids())
    assert np.all(a2.values()[mask] == array.values()[mask])
    assert a2.values(format="arrow").null_count == 0
    assert np.all(a2.values()[~mask] == 42)


@mark.parametrize("fill", [None, 0])
def test_align_empty_source(fill):
    array = IndexedArray(pa.array([], type=pa.int64()), pa.array([], type=pa.int64()))

    aligned = array.align([30, 10], fill=fill)

    assert np.all(aligned.ids() == [30, 10])
    assert aligned.values(format="arrow").to_pylist() == [fill, fill]
