# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Basic set statistics.
"""

from typing import override

import pyarrow as pa

from lenskit._accel import data as _data_accel
from lenskit.data import ID, ItemList
from lenskit.data.accum import Accumulator
from lenskit.data.types import IDSequence
from lenskit.metrics import Metric

from ._base import ListMetric


class ListLength(ListMetric):
    """
    Report the length of the output (recommendation list or predictions).

    Stability:
        Caller
    """

    label = "N"

    def measure_list(self, recs: ItemList, test: ItemList) -> float:
        return len(recs)


class TestItemCount(ListMetric):
    """
    Report the number of test items.

    Stability:
        Caller
    """

    label = "TestItemCount"

    def measure_list(self, recs: ItemList, test: ItemList) -> float:
        return len(test)


class UniqueItemCount(Metric[pa.Array | IDSequence, int]):
    """
    Count the number of unique items in the recommendation lists.

    When possible, Arrow ID arrays are counted in a native Rust set. Mixed ID
    types use Python equality to avoid lossy coercions. Null Arrow IDs are
    invalid.

    Stability:
        Caller
    """

    def measure_list(self, recs: ItemList, test: ItemList) -> pa.Array | IDSequence:
        ids = recs.ids(format="arrow")
        # Arrow can coerce str IDs to bytes when an object ndarray mixes both.
        # If ItemList retains those original objects, honor the previous count.
        if (
            pa.types.is_binary(ids.type) or pa.types.is_large_binary(ids.type)
        ) and not ids.null_count:
            cached = recs._ids_numpy
            if cached is not None and cached.dtype.kind == "O":
                return cached
        return ids

    def create_accumulator(self):
        return UniqueItemAccumulator()


class UniqueItemAccumulator(Accumulator[pa.Array | IDSequence, int]):
    _ids: _data_accel.IDSet | set[ID]

    def __init__(self):
        self._ids = _data_accel.IDSet()

    @override
    def add(self, value: pa.Array | IDSequence) -> None:
        if len(value) == 0:
            return

        if isinstance(value, (pa.Array, pa.ChunkedArray)) and value.null_count:
            raise ValueError("item IDs must not contain null values")

        if isinstance(self._ids, _data_accel.IDSet):
            if isinstance(value, pa.Array) and not isinstance(value, pa.ExtensionArray):
                try:
                    self._ids.add(value)
                    return
                except TypeError:
                    # Different Arrow ID types can appear in independent lists.
                    # Fall back to Python equality rather than coercing IDs.
                    pass
            self._ids = set(self._ids.id_array().to_pylist())

        if isinstance(value, (pa.Array, pa.ChunkedArray)):
            if isinstance(value.type, pa.BaseExtensionType):
                self._ids.update(value.to_numpy(zero_copy_only=False))
            else:
                self._ids.update(value.to_pylist())
        else:
            self._ids.update(value)  # ty: ignore[invalid-argument-type]

    @override
    def accumulate(self) -> int:
        return len(self._ids)
