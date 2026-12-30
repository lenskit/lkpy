from collections.abc import Sequence
from typing import Literal

import numpy as np
import pyarrow as pa
from pydantic import JsonValue

from lenskit.data.matrix import SparseRowArray
from lenskit.data.types import ID
from lenskit.parallel import AccelTask

def transpose_csr(
    matrix: SparseRowArray, permute: bool
) -> tuple[pa.Array, pa.Int32Array, pa.Array | None]: ...
def is_sorted_coo(data: list[pa.RecordBatch], c1: str, c2: str) -> bool: ...
def argsort_descending(data: pa.Array) -> pa.Int32Array: ...
def argtopn(data: pa.Array, n: int) -> pa.Int32Array: ...
def negative_mask(n: int, indices: pa.Int32Array) -> pa.BooleanArray:
    """
    Efficiently create a boolean array that is true everywhere except ``indices``.
    """

def id_array(ids: Sequence[ID]) -> pa.Array:
    """
    Helper implementation for :func:`lenskit.data.id_array`.
    """

def count_cooc(
    n_groups: int,
    n_items: int,
    groups: pa.Int32Array,
    cols: pa.Int32Array,
    *,
    ordered: bool = False,
    diagonal: bool = True,
) -> AccelTask[list[pa.RecordBatch]]:
    """
    Count co-occurrences of items in groups, returning a sparse matrix of counts.
    """

def dense_cooc(
    n_groups: int,
    n_items: int,
    groups: pa.Int32Array,
    cols: pa.Int32Array,
    *,
    diagonal: bool = True,
) -> AccelTask[np.ndarray[tuple[int, int], np.dtype[np.float32]]]:
    """
    Count co-occurrences of items in groups, returning a **dense** matrix of counts.
    """

def scatter_array[A: pa.Array = pa.Array](dst: A, idx: pa.Array, src: A) -> A:
    """
    Create a new array merging a base array with the scattered content of a second array.
    """

def scatter_array_empty[A: pa.Array = pa.Array](dst_size: int, idx: pa.Array, src: A) -> A:
    """
    Scatter array elements into a new, otherwise-empty array.
    """

def sample_negatives(
    coords: CoordinateTable,
    rows: np.ndarray[tuple[int], np.dtype[np.int32]],
    n_cols: int,
    *,
    n: int = 1,
    max_attempts: int = 10,
    pop_weighted: bool = False,
    seed: int,
) -> np.ndarray[tuple[int, int], np.dtype[np.int32]]: ...
def hash_array(arr: pa.Array, /) -> str: ...
def pyon_loads(data: str) -> JsonValue: ...

class IDIndex:
    """
    Backend implementation for ID indexes / vocabularies.
    """
    def __init__(self, ids: pa.Array | None = None): ...
    def get_index(self, id: ID) -> int | None: ...
    def get_indexes(self, ids: pa.Array) -> pa.Int32Array: ...
    def id_array(self) -> pa.Array: ...
    def __len__(self) -> int: ...

class IDSet:
    """A set of IDs stored in the native type of the first nonempty Arrow array."""

    def __init__(self): ...
    def add(self, ids: pa.Array) -> None:
        """Add IDs of the same Arrow type; empty arrays do not select a type."""
    def __len__(self) -> int: ...
    def id_array(self) -> pa.Array:
        """Return the unordered contents, or an empty null array if uninitialized."""

class TableDedup:
    def __init__(
        self,
        schema: pa.Schema,
        *,
        columns: Sequence[str] | None = None,
        row_compare: Literal["hash", "full", "short-hash"] = "hash",
    ): ...
    @property
    def columns(self) -> Sequence[str] | None: ...
    @property
    def schema(self) -> pa.Schema: ...
    @property
    def unique_count(self) -> int: ...
    def dedup_batch(self, batch: pa.RecordBatch, *, reversed: bool = False) -> pa.RecordBatch: ...
    def count_duplicates(self, batch: pa.RecordBatch) -> int: ...

class CoordinateTable:
    def __init__(self, dims: int): ...
    def copy(self) -> CoordinateTable: ...
    def dimensions(self) -> int: ...
    def __len__(self) -> int: ...
    def entry_count(self) -> int: ...
    def unique_count(self) -> int: ...
    def extend(self, batch: pa.RecordBatch | list[pa.RecordBatch]) -> tuple[int, int]: ...
    def contains(self, *coords: int) -> bool: ...
    def find(self, *coords: int) -> int | None: ...
    def _get_coord(self, dim: int, position: int) -> int: ...
