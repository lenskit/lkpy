# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Data containers, the internal storage of data sets.
"""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from shutil import rmtree

import pyarrow as pa
from pyarrow.parquet import read_table, write_table

from lenskit._accel import data as _data_accel
from lenskit.logging import Stopwatch, get_logger

from .schema import DataSchema

_log = get_logger(__name__)


@dataclass(eq=False, order=False)
class DataContainer:
    """
    A general container for the data backing a dataset.
    """

    schema: DataSchema
    tables: dict[str, pa.Table]
    _sorted: bool = False

    def normalize(self):
        """
        Normalize data to adhere to the expectations of the most current schema.
        """

        self._sort_matrix_relationships()

    def _sort_matrix_relationships(self):
        if self._sorted or self.schema.version >= "2025.3":
            return

        for name, rel in self.schema.relationships.items():
            if len(rel.entities) == 2 and not rel.repeats.is_present:
                # make sure they are a sorted matrix
                tbl = self.tables[name]
                e_cols = [e + "_num" for e in rel.entities]
                if not _data_accel.is_sorted_coo(tbl.to_batches(), *e_cols):
                    _log.debug("sorting non-repeating relationship %s", name)
                    self.tables[name] = tbl.sort_by([(c, "ascending") for c in e_cols])

        self._sorted = True

    def __getstate__(self):
        # work around Ray's broken serialization of extension types
        state = dict(self.__dict__)
        state["tables"] = {name: _make_compat_table(tbl) for name, tbl in self.tables.items()}
        state["_rel_coords"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.tables = {name: _resolve_compat_table(tbl) for name, tbl in state["tables"].items()}

    def save(self, path: str | PathLike[str], *, summary: bool = True):
        """
        Save the data to disk.
        """
        from ._summary import save_stats

        path = Path(path)
        _log.info("saving dataset to %s", path)

        if path.exists():
            _log.warning("%s: path already exists, removing", path)
            rmtree(path)

        _log.debug("ensuring path %s exists", path)
        path.mkdir(exist_ok=True, parents=True)

        _log.debug("writing schema")
        with open(path / "schema.json", "wt") as jsf:
            print(self.schema.model_dump_json(), file=jsf)

        for name, table in self.tables.items():
            _log.debug("writing table %s (%d rows)", name, table.num_rows)
            write_table(table, path / f"{name}.parquet", compression="zstd")

        if summary:
            _log.debug("writing summary file")
            save_stats(self, path / "summary.md")

    @classmethod
    def load(cls, path: str | PathLike[str]):
        """
        Load data from disk.
        """
        path = Path(path)

        timer = Stopwatch()
        _log.info("loading dataset from %s", path)
        _log.debug("reading schema")
        schema_file = path / "schema.json"
        schema = DataSchema.model_validate_json(schema_file.read_text(encoding="utf8"))

        tables = {}
        for name in schema.entities:
            _log.debug("reading entity table %s", name, table=name, time=timer.elapsed())
            tables[name] = read_table(path / f"{name}.parquet").combine_chunks()

        for name in schema.relationships:
            _log.debug("reading relationship table %s", name, table=name, time=timer.elapsed())
            tables[name] = read_table(path / f"{name}.parquet").combine_chunks()

        _log.debug("finished loading data set in %s", timer, time=timer.elapsed())
        return cls(schema, tables)


def _make_compat_table(tbl: pa.Table):
    schema = tbl.schema
    ftypes = {}

    for name in schema.names:
        field = schema.field(name)
        if isinstance(field.type, pa.BaseExtensionType):
            ftypes[name] = field.type.storage_type
        else:
            ftypes[name] = field.type

    compat_schema = pa.schema(ftypes)
    return schema, tbl.cast(compat_schema, safe=True)


def _resolve_compat_table(data: tuple[pa.Schema, pa.Table]):
    schema, table = data
    return table.cast(schema)
