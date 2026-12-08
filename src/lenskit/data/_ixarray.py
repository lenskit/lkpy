# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Indexed array data structure.
"""

from __future__ import annotations

import warnings
from os import fspath
from pathlib import Path
from typing import Any, Literal, LiteralString, overload

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import torch
from numpy.typing import NDArray

from lenskit._accel import data as _data_accel
from lenskit.data import ID, id_array
from lenskit.diagnostics import DataWarning

from ._arrow import get_indexer
from ._mtarray import MTArray
from .types import ArrayIndexer, ArrayInput, IDArray, IDSequence

_warn_skips = (fspath(Path(__file__).parent.parent),)


class IndexedArray:
    """
    An array associated with an index of identifiers.  An IndexedArray functions
    much like a :class:`pandas.Series`, but is backed by LensKit's ID indexes
    (also used by :class:`Vocabulary`) instead of a :class:`pandas.Index`.
    Indexed arrays are *immutable*: you cannot modify them, only create new
    ones.

    Pay attention to the following differences between an IndexedArray and a
    :class:`pandas.Series`:

    - Indexed IDs must be unique.
    - Indexing (via :meth:`__getitem__`) is position-based, not ID-based. To
      select by ID, use :meth:`get` or :meth:`align`.
    - Values (but not IDs) may be null.
    - Indexed arrays cannot be mutated in-place.

    Use :class:`ItemList` when you want to store multiple fields for the same
    IDs.

    Args:
        ids:
            The IDs used to index this array.  If an ``IndexedArray`` is provided,
            its ID index is used.
        values:
            The values for the array.  If ``None``, a new array with all-null values
            is created.
    """

    _index: _data_accel.IDIndex
    _values: MTArray

    @overload
    def __init__(self, ids: IDSequence | pd.Index, values: ArrayInput): ...
    @overload
    def __init__(self, series: pd.Series, /): ...
    def __init__(
        self,
        ids: IDSequence | pd.Series | pd.Index | IndexedArray,
        values: ArrayInput | None = None,
    ):
        if isinstance(ids, pd.Series):
            if values is None:
                warnings.warn(
                    "received values and series, assuming series values are IDs",
                    DataWarning,
                    skip_file_prefixes=_warn_skips,
                )
            assert values is None, "cannot supply both values and series"
            values = pa.Array.from_pandas(ids.values)
            ids = ids.index

        if values is None:
            values = pa.nulls(len(ids))

        if len(values) != len(ids):
            raise ValueError("ids and values must have the same length")

        if isinstance(ids, IndexedArray):
            self._index = ids._index
        else:
            self._index = _data_accel.IDIndex(id_array(ids))
        self._values = MTArray.wrap(values)

    @overload
    def ids(self, *, format: Literal["numpy"] = "numpy") -> IDArray: ...
    @overload
    def ids(self, *, format: Literal["arrow"]) -> pa.Array: ...
    def ids(self, *, format: LiteralString = "numpy"):
        """
        Get the ID array of IDs for this indexed array.
        """
        arr = self._index.id_array()
        match format:
            case "numpy":
                return arr.to_numpy(zero_copy_only=False)
            case "arrow":
                return arr
            case _:  # pragma: no cover
                raise ValueError(f"invalid format {format}")

    @overload
    def values(self, *, format: Literal["numpy"] = "numpy") -> NDArray[np.generic]: ...
    @overload
    def values(self, *, format: Literal["torch"], device: str | None = None) -> torch.Tensor: ...
    @overload
    def values(self, *, format: Literal["arrow"]) -> pa.Array: ...
    def values(self, *, format: LiteralString = "numpy", device: str | None = None):
        """
        Get the values from this indexed array.

        Args:
            format:
                The array format to return.
            device:
                The device to return the array on (when applicable).

        Returns:
            The value array, converted to the desired format if needed.
        """
        return self._values.to(format=format, device=device)

    def get(self, id: ID, *, missing: Literal["error", "null"] | None = "error") -> Any:
        """
        Get the value at the specified ID.

        Args:
            id: The ID of the item to retrieve.
        Returns:
            The array element at the specified ID.
        """
        idx = self._index.get_index(id)
        if idx is None:
            if missing == "error":
                raise KeyError(f"{id}")
            else:
                return None
        else:
            arr = self._values.arrow()
            return arr[idx].as_py()

    def get_index(self, id: ID) -> int | None:
        """
        Get the index for the specified ID.
        """
        return self._index.get_index(id)

    def align(
        self,
        ids: IDSequence,
        *,
        missing: Literal["error", "null"] | None = None,
        fill: Any = None,
    ) -> IndexedArray:
        """
        Re-align the array to use the specified sequence of IDs.

        Args:
            ids:
                An array or list of IDs to retrieve.
            missing:
                How to handle missing IDs.  If ``None`` (the default),
                it will fill with a value if ``fill`` is not ``None``, and
                return an array with null entries at the missing positions
                otherwise.
            fill:
                The value to supply for IDs that are not present in the
                array, when ``missing=None``.
        """
        ids = pa.array(ids)
        indexes = self._index.get_indexes(ids)
        if missing == "error" and indexes.null_count > 0:
            raise KeyError("indexes not found")

        # TODO: implement backend-specific without scattering
        my_values = self._values.arrow()
        assert isinstance(my_values, pa.Array)
        values = my_values.take(indexes)
        if missing is None and fill is not None:
            # we can't just use fill_null because that will fill original nulls too
            values = pc.replace_with_mask(
                values, pc.invert(indexes.is_valid()), pa.scalar(fill).cast(values.type)
            )

        return IndexedArray(ids, values)

    def __len__(self) -> int:
        "Get the length of the array."
        return len(self._index)

    @overload
    def __getitem__(self, int, /) -> Any: ...
    @overload
    def __getitem__(self, index: ArrayIndexer, /) -> IndexedArray: ...
    def __getitem__(self, index, /):
        """
        Subset this array with NumPy-style index.
        """
        if np.isscalar(index):
            arr = self._values.arrow()
            return arr[index].as_py()

        sel = get_indexer(index)
        ids = self._index.id_array()
        # TODO: deal with missing kernels
        if pa.types.is_string_view(ids.type):
            ids = ids.cast(pa.string())
        elif pa.types.is_binary_view(ids.type):
            ids = ids.cast(pa.binary())
        ids = sel(ids)
        values = sel(self._values.arrow())
        return IndexedArray(ids, values)
