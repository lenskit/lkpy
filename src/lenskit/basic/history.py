# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Components that look up user history from the training data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, override

import numpy as np
import pandas as pd

from lenskit.data import Dataset, ItemList, MatrixRelationshipSet, QueryInput, RecQuery
from lenskit.diagnostics import DataError
from lenskit.logging import get_logger, trace
from lenskit.pipeline import Component
from lenskit.training import Trainable, TrainingOptions

_log = get_logger(__name__)


@dataclass
class LookupConfig:
    interaction_class: str | None = None
    """
    The name of the interaction class to use.  Leave ``None`` to use the
    dataset's default interaction class.
    """


class UserTrainingHistoryLookup(Component[RecQuery], Trainable):
    """
    Look up a user's history from the training data.

    Stability:
        Caller
    """

    config: LookupConfig

    interactions: MatrixRelationshipSet | None

    @override
    def is_trained(self):
        return hasattr(self, "interactions")

    @override
    def train(self, data: Dataset, options: TrainingOptions = TrainingOptions()):
        ints = data.interactions(self.config.interaction_class)
        if "user" not in ints.entities:
            _log.info("interactions do not involve users, skipping history lookup")
            self.interactions = None
            return

        if "item" not in ints.entities:  # pragma: nocover
            raise DataError("interactions must have item columns")

        self.interactions = ints.matrix(row_entity="user", col_entity="item")

    def __call__(self, query: QueryInput) -> RecQuery:
        """
        Look up the user's data from the training history (if needed), and
        ensure a fully-populated :class:`RecQuery`.
        """
        query = RecQuery.create(query)
        if query.user_id is None:
            trace(_log, "no user ID")
            return query

        if self.interactions is None:
            trace(_log, "no training interactions for user %s", query.user_id)
            return query

        id_type = self.interactions.row_vocabulary.ids().dtype
        if isinstance(query.user_id, str) and issubclass(id_type.type, np.number):
            query.user_id = id_type.type(query.user_id)

        if query.history_items is None:
            trace(_log, "looking up history for user %s", query.user_id)
            query.history_items = self.interactions.row_items(query.user_id)
            if query.history_items is not None:
                _log.debug(
                    "fetched %d history items for user %s", len(query.history_items), query.user_id
                )
            else:
                _log.debug("no history found for user %s", query.user_id)

        return query


@dataclass
class KnownRatingConfig(LookupConfig):
    score: Literal["rating", "indicator"] | None = None
    """
    The field name to use to score items, or ``"indicator"`` to score with 0/1
    based on presence in the training data.  The default, ``None``, uses ratings
    if available, and otherwise scores with ` for interacted items and leaves
    un-interacted items unscored.
    """
    source: Literal["training", "query"] = "training"
    """
    Whether to get the known ratings from the training data or from the query.
    """


class KnownRatingScorer(Component[ItemList], Trainable):
    """
    Score items by returning their values from the training data.

    Stability:
        Caller
    """

    config: KnownRatingConfig
    interactions: MatrixRelationshipSet

    @override
    def is_trained(self):
        return hasattr(self, "interactions")

    @override
    def train(self, data: Dataset, options: TrainingOptions = TrainingOptions()):
        if self.config.source == "query":
            return

        self.interactions = data.interactions(self.config.interaction_class).matrix()

    def __call__(self, query: QueryInput, items: ItemList) -> ItemList:
        query = RecQuery.create(query)

        # figure out what scores we start with
        ilist = None
        if self.config.source == "query" and query.query_items is not None:
            ilist = query.query_items

        elif (
            self.config.source == "training"
            and query.user_id is not None
            and query.user_id in self.interactions.row_vocabulary
        ):
            ilist = self.interactions.row_items(query.user_id)

        if ilist is None:
            scores = None
        elif self.config.score == "indicator":
            scores = pd.Series(1.0, index=ilist.ids())
        else:
            scores = ilist.field("rating", format="pandas", index="ids")
            if scores is None and self.config.score is None:
                scores = pd.Series(1.0, index=ilist.ids())

        if scores is None:
            scores = pd.Series(np.nan, index=items.ids())

        scores = scores.reindex(
            items.ids(), fill_value=0.0 if self.config.score == "indicator" else np.nan
        )
        return ItemList(items, scores=scores.values)  # type: ignore
