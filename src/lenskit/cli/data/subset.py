# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Literal

import click

from lenskit.data import Dataset, ItemListCollection
from lenskit.logging import get_logger
from lenskit.random import random_generator

_log = get_logger(__name__)


@click.command("subset")
@click.option(
    "--item-lists", is_flag=True, help="Write an ItemListCollection instead of a Dataset."
)
@click.option(
    "--layout",
    type=click.Choice(["native", "flat"]),
    default="native",
    help="Specify layout for item list output.",
)
@click.option(
    "--sample-rows",
    type=int,
    metavar="N",
    help="Subset to at most N rows of the interaction data",
)
@click.argument("src", required=True, type=Path)
@click.argument("dst", required=True, type=Path)
def subset(
    src: Path,
    dst: Path,
    sample_rows: int | None,
    item_lists: bool,
    layout: Literal["native", "flat"],
):
    """
    Subset a LensKit dataset.

    The input SRC can be either a LensKit native dataset or a Parquet file
    containing an item list collection in native format.  The "rows" in this
    subsetting operation are entire rows of the interaction matrix, typically
    users.
    """

    dataset: Dataset | None = None
    lists: ItemListCollection
    if src.is_file():
        _log.info("loading ItemListCollection from %s", src)
        lists = ItemListCollection.load_parquet(src)
    else:
        _log.debug("loading Dataset from %s", src)
        dataset = Dataset.load(src)
        _log.info("extracting default interactions")
        if len(dataset.schema.relationships) > 1:
            _log.warning("Dataset has multiple relationships, only default interactions are subset")

        # TODO: support non-default interactions / multiple interaction sets
        lists = dataset.interactions().matrix().to_ilc()

    if sample_rows is not None:
        lists = _subset_lists(lists, sample_rows)

    if item_lists:
        _log.info("saving ItemListCollection Parquet in %s layout to %s", layout, dst)
        lists.save_parquet(dst, layout=layout)
    else:
        _log.info("saving full dataset to %s", dst)
        lists.to_dataset().save(dst)


def _subset_lists(lists: ItemListCollection, n: int) -> ItemListCollection:
    """
    Subset the user lists.
    """
    if len(lists) <= n:
        _log.warning("input count exceeds target count, keeping all")
        return lists

    rng = random_generator()

    _log.info("subsetting lists")
    _log.debug("picking row indices")
    rows = rng.choice(len(lists), n, replace=True)

    _log.debug("converting to arrow table")
    table = lists.to_arrow()
    _log.debug("subsetting arrow table")
    table = table.take(rows)
    _log.debug("converting back to item list collection")
    return ItemListCollection.from_arrow(table)
