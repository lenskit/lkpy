# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import numpy as np
import pyarrow as pa

import hypothesis.extra.numpy as nph
import hypothesis.strategies as st
from hypothesis import given

from lenskit._accel import data as _data_accel


@given(
    nph.arrays(
        dtype=nph.integer_dtypes(endianness="=", sizes=(16, 32, 64)),
        shape=nph.array_shapes(max_dims=1),
        unique=True,
    )
)
def test_integer_index(arr):
    idx = _data_accel.IDIndex(pa.array(arr))
    assert len(idx) == len(arr)
    assert np.all(idx.id_array().to_numpy() == arr)
    for i, id in enumerate(arr):
        assert idx.get_index(id) == i
    assert np.all(idx.get_indexes(pa.array(arr)) == np.arange(len(arr)))


@given(
    st.sets(st.emails()),
    st.sampled_from(
        [
            pa.string(),
            pa.large_string(),
            pa.string_view(),
        ]
    ),
)
def test_string_index(strs, atype):
    strs = list(strs)
    arr = pa.array(strs, type=atype)

    idx = _data_accel.IDIndex(arr)
    assert len(idx) == len(arr)
    assert np.all(idx.id_array().to_numpy(zero_copy_only=False) == strs)
    for i, id in enumerate(strs):
        assert idx.get_index(id) == i
    assert np.all(idx.get_indexes(arr) == np.arange(len(arr)))


@given(st.sets(st.uuids()))
def test_uuid_index(strs):
    strs = list(strs)
    arr = pa.array(strs, type=pa.uuid())
    idx = _data_accel.IDIndex(arr)
    assert len(idx) == len(arr)

    for id1, id2 in zip(idx.id_array().cast(pa.uuid()).tolist(), strs):
        assert id1 == id2

    for i, id in enumerate(strs):
        assert idx.get_index(id.bytes) == i
    assert np.all(idx.get_indexes(arr) == np.arange(len(arr)))
