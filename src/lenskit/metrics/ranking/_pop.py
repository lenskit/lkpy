# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Literal, override

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from lenskit.data import Dataset, ItemList, Vocabulary

from ._base import ListMetric, RankingMetricBase


class MeanPopRank(ListMetric, RankingMetricBase):
    r"""
    Compute the _obscurity_ (mean popularity rank) of the recommendations.

    Unlike other metrics, this metric requires access to the training dataset in
    order to compute item popularity metrics.  Supply this as a constructor
    parameter.

    This metric represents the popularity rank as a quantile, based on the
    either the number of distinct users who have interacted with the item, or
    the total interactions (depending on the options — distinct users is the
    default).

    Let $q_i$ be the _popularity rank_, represented as a quantile, of item $i$.
    $q_i = 1$ for the most-popular item; $q_i=0$ for an item with no users or
    interactions (the quantiles are min-max scaled). This metric computes the
    mean of the quantile popularity ranks for the recommended items:

    .. math::
        \mathcal{M}(L) = \frac{1}{|L|} \sum_{i \in L} q_i

    This metric is based on the ``obscurity'' metric of
    :cite:t:`ekstrandSturgeonCoolKids2017` and the popularity-based item novelty
    metric of :cite:t:`vargasRankRelevanceNovelty2011`.

    Stability:
        Caller
    """

    items: Vocabulary
    item_ranks: NDArray[np.float64]

    def __init__(
        self,
        data: Dataset,
        *,
        n: int | None = None,
        k: int | None = None,
        count: Literal["users", "interactions"] = "users",
    ):
        super().__init__(n, k=k)
        stats = data.item_stats()
        match count:
            case "users":
                counts = stats["user_count"].values
            case "interactions":
                counts = stats["count"].values
            case _:  # pragma: nocover
                raise ValueError(f"invalid count {count}")

        # item stats are aligned with vocabulary, so this will be true
        assert len(counts) == data.item_count

        # If we just computed quantiles, items with count 0 would have a small
        # positive count. Let's quantile just the positive items, filling in to
        # an array of zeros.
        ranks = np.zeros(len(counts))
        pos_mask = counts > 0  # ty: ignore[unsupported-operator]
        n_pos = np.sum(pos_mask)

        pos_ranks = rankdata(counts[pos_mask], method="average")
        pos_ranks /= n_pos
        ranks[pos_mask] = pos_ranks

        self.items = data.items
        self.item_ranks = ranks

    @override
    def measure_list(self, recs: ItemList, test: ItemList) -> float:
        recs = self.truncate(recs)
        nrecs = len(recs)
        if nrecs == 0:
            return np.nan

        item_nums = recs.numbers(vocabulary=self.items, missing="negative")
        ranks = self.item_ranks[item_nums[item_nums >= 0]]
        return ranks.mean()
