# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Basic set statistics.
"""

from typing import override

import numpy as np
import pyarrow as pa

from lenskit._accel import data as _data_accel
from lenskit.data import ItemList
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


class UniqueItemCount(Metric[pa.Array, int]):
    """
    Count the number of unique items in the recommendation lists.

    Stability:
        Caller
    """

    def measure_list(self, recs: ItemList, test: ItemList) -> pa.Array:
        return recs.ids(format="arrow")

    def create_accumulator(self):
        return UniqueItemAccumulator()


class UniqueItemAccumulator(Accumulator):
    def __init__(self):
        self._ids = _data_accel.IDSet()
        self._batch_type: pa.DataType | None = None
        self._pending: list[pa.Array] = []

    def _flush(self) -> None:
        if self._pending:
            self._ids.update(pa.concat_arrays(self._pending))
            self._pending.clear()

    @override
    def add(self, value: IDSequence | pa.Array) -> None:
        if isinstance(value, pa.Array):
            # Cross the Arrow bridge once per batch of short lists. Let Rust
            # validate the first array of each type and any array with nulls.
            if len(value) < 64 and value.type == self._batch_type and not value.null_count:
                self._pending.append(value)
                if len(self._pending) == 32:
                    self._flush()
            else:
                self._flush()
                self._ids.update(value)
                self._batch_type = value.type
        elif isinstance(value, np.ndarray) and value.dtype.kind in "iu":
            self._ids.update(pa.array(value))
        elif isinstance(value, pa.ChunkedArray):
            for chunk in value.chunks:
                self._ids.update(chunk)
        else:
            self._ids.update_values(value)

    @override
    def accumulate(self) -> int:
        self._flush()
        return len(self._ids)
