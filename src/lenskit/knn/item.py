# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Item-based k-NN collaborative filtering.
"""

# pyright: basic
from __future__ import annotations

import gc
import warnings
from typing import Literal, override

import numpy as np
import pyarrow as pa
import scipy.sparse.linalg as spla
from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
from scipy.sparse import coo_array, csc_array

from lenskit import _accel
from lenskit.data import Dataset, FeedbackType, ItemList, QueryInput, RecQuery, Vocabulary
from lenskit.data.matrix import SparseRowArray
from lenskit.diagnostics import DataWarning
from lenskit.logging import Stopwatch, batchable_warning, get_logger, item_progress, trace
from lenskit.logging._resource import cur_memory, max_memory
from lenskit.parallel import ensure_parallel_init, run_accel_task
from lenskit.pipeline import Component
from lenskit.training import Trainable, TrainingOptions

__all__ = ["ItemKNNConfig", "ItemKNNScorer"]

_log = get_logger(__name__)
MAX_BLOCKS = 1024
MISSING_HISTORY_KEY = "lenskit.knn.item.NO_HISTORY"


class ItemKNNConfig(BaseModel, extra="forbid"):
    "Configuration for :class:`ItemKNNScorer`."

    max_nbrs: PositiveInt = Field(20, validation_alias=AliasChoices("max_nbrs", "nnbrs", "k"))
    """
    The maximum number of neighbors for scoring each item.
    """
    min_nbrs: PositiveInt = 1
    """
    The minimum number of neighbors for scoring each item.
    """
    min_sim: PositiveFloat = 1.0e-6
    """
    Minimum similarity threshold for considering a neighbor.  Must be positive;
    if less than the smallest 32-bit normal (:math:`1.175 \\times 10^{-38}`), is
    clamped to that value.
    """
    save_nbrs: PositiveInt | None = None
    """
    The number of neighbors to save per item in the trained model (``None`` for
    unlimited).
    """
    feedback: FeedbackType = "explicit"
    """
    The type of input data to use (explicit or implicit).  This affects data
    pre-processing and aggregation.
    """
    block_size: int = 250
    """
    The block size for computing item similarity blocks in parallel.  Only
    affects performance, not behavior.
    """
    centering: Literal["item", "global"] = "item"
    """
    How to center ratings before computing similarities (explicit feedback
    only).  ``"item"`` subtracts each item's mean rating; ``"global"`` subtracts
    the global mean of all training ratings, following the global mean-centering
    idea of :cite:t:`wiyono:gmcc`.  In both cases, scores are computed from
    item-mean-centered ratings; this option only changes the similarities.

    Global centering keeps LensKit's cosine similarity over full item vectors,
    so it is not the full GMCC measure, which normalizes over co-rating users
    only.
    """

    @field_validator("min_sim", mode="after")
    @staticmethod
    def clamp_min_sim(sim) -> float:
        return max(sim, float(np.finfo(np.float64).smallest_normal))

    @model_validator(mode="after")
    def check_centering(self) -> ItemKNNConfig:
        if self.centering != "item" and not self.explicit:
            raise ValueError("centering options are only supported with explicit feedback")
        return self

    @property
    def explicit(self) -> bool:
        """
        Query whether this is in explicit-feedback mode.
        """
        return self.feedback == "explicit"


class ItemKNNScorer(Component[ItemList], Trainable):
    """
    Item-item nearest-neighbor collaborative filtering feedback. This item-item
    implementation is based on the description of item-based CF by
    :cite:t:`deshpande:iknn` and hard-codes several design decisions found to
    work well in the previous Java-based LensKit code :cite:p:`lenskit-java`. In
    explicit-feedback mode, its output is equivalent to that of the Java
    version.

    .. note::

        This component must be used with queries containing the user's history,
        either directly in the input or by wiring its query input to the output of a
        user history component (e.g., :class:`~lenskit.basic.UserTrainingHistoryLookup`).

    Stability:
        Caller
    """

    config: ItemKNNConfig

    items: Vocabulary
    "Vocabulary of item IDs."
    item_means: np.ndarray[tuple[int], np.dtype[np.float32]] | None
    "Mean rating for each known item."
    item_counts: np.ndarray[tuple[int], np.dtype[np.int32]]
    "Number of saved neighbors for each item."
    sim_matrix: SparseRowArray
    "Similarity matrix (sparse CSR tensor)."

    @override
    def is_trained(self):
        return hasattr(self, "sim_matrix")

    @override
    def train(self, data: Dataset, options: TrainingOptions = TrainingOptions()):
        """
        Train a model.

        The model-training process depends on ``save_nbrs`` and ``min_sim``, but *not* on other
        algorithm parameters.

        Args:
            ratings:
                (user,item,rating) data for computing item similarities.
        """
        ensure_parallel_init()
        # Training proceeds in 2 steps:
        # 1. Normalize item vectors to be mean-centered and unit-normalized
        # 2. Compute similarities with pairwise dot products
        timer = Stopwatch()
        _log.info("beginning IKNN training for %d items", data.item_count)

        field = "rating" if self.config.explicit else None
        rmat = data.interactions().matrix().scipy(field, layout="coo").astype(np.float32)
        n_rows, n_items = rmat.shape
        _log.info(
            "[%s] made sparse matrix for %d users (%d ratings of %d items)",
            timer,
            n_rows,
            rmat.nnz,
            n_items,
        )

        rmat, means = self._center_ratings(timer, rmat)
        rmat = self._normalize_rows(timer, rmat)

        # convert matrix & its transpose to Arrow for Rust computation
        ui_mat = SparseRowArray.from_scipy(rmat.tocsr())
        iu_mat = SparseRowArray.from_scipy(rmat.T.tocsr())
        del rmat
        _log.debug("[%s] prepared working matrices, memory use %s", timer, max_memory())

        _log.info("[%s] computing similarity matrix", timer)
        with item_progress("Neighborhoods", total=n_items) as pb:
            smat = run_accel_task(
                _accel.knn.compute_similarities(
                    ui_mat,
                    iu_mat,
                    (n_rows, n_items),
                    self.config.min_sim,
                    self.config.save_nbrs,
                ),
                progress=pb,
            )
        _log.debug("[%s] computed matrix, memory use %s", timer, max_memory())
        assert isinstance(smat, list)
        smat = pa.chunked_array(smat)
        smat = smat.combine_chunks()
        assert pa.types.is_large_list(smat.type)
        smat = SparseRowArray.from_array(smat)
        gc.collect()
        _log.debug(
            "[%s] combined chunks, memory use %s (peak %s)", timer, cur_memory(), max_memory()
        )
        lengths = np.diff(smat.offsets)

        _log.info(
            "[%s] found neighborhoods for %d of %d items",
            timer,
            np.sum(lengths > 0),
            n_items,
        )

        assert smat.values is not None
        _log.info("[%s] computed %d neighbor pairs", timer, len(smat.values))
        assert smat.offsets[-1].as_py() == len(smat.values), (
            f"{smat.offsets[-1]} != {len(smat.values)}"
        )

        self.items = data.items
        self.item_means = np.asarray(means)
        self.item_counts = np.diff(smat.offsets.to_numpy())
        self.sim_matrix = smat
        _log.debug("[%s] done, memory use %s", timer, max_memory())

    def _center_ratings(
        self, timer, rmat: coo_array
    ) -> tuple[coo_array | csc_array, np.ndarray | None]:
        if self.config.explicit:
            trmat = rmat.tocsc()
            counts = np.diff(trmat.indptr)
            sums = trmat.sum(axis=0)
            means = np.zeros(sums.shape, dtype=np.float32)
            # manual divide to avoid division by zero
            np.divide(sums, counts, out=means, where=counts > 0)
            if self.config.centering == "global":
                trmat.data = trmat.data - np.mean(trmat.data, dtype=np.float64).astype(np.float32)
            else:
                trmat.data = trmat.data - np.repeat(means, counts)
            if np.allclose(trmat.data, 0.0):
                _log.warning("normalized ratings are zero, centering is not recommended")
                warnings.warn(
                    "Ratings seem to have the same value, centering is not recommended.",
                    DataWarning,
                )
            _log.debug("[%s] centered, memory use %s", timer, max_memory())
            return trmat, means
        else:
            return rmat, None

    def _normalize_rows(self, timer, rmat: coo_array | csc_array) -> coo_array:
        norms = spla.norm(rmat, 2, axis=0)
        # clamp small values to avoid divide by 0 (only appear when an entry is all 0)
        cmat = rmat / np.maximum(norms, np.finfo("f4").smallest_normal)
        assert cmat.shape == rmat.shape
        _log.debug("[%s] normalized, memory use %s", timer, max_memory())
        return cmat.astype(np.float32)

    @override
    def __call__(self, query: QueryInput, items: ItemList) -> ItemList:
        ensure_parallel_init()

        # A caller that hands us a bare user ID has no history-bearing component in
        # front of us, so an absent history is a pipeline configuration problem. A
        # caller that hands us a query has already run one, and an absent history
        # there just means it found nothing for this user — usually an unknown user.
        query_supplied = isinstance(query, RecQuery)
        query = RecQuery.create(query)
        trace(_log, "beginning prediction for %s", query.label)

        ratings = query.query_items
        if ratings is None or len(ratings) == 0:
            if ratings is None and not query_supplied:
                batchable_warning(
                    _log,
                    MISSING_HISTORY_KEY,
                    "no query items for %s, did you omit a history component?",
                    query.label,
                )
            _log.debug("%s has no history, returning", query.label)
            return ItemList(items, scores=np.nan)

        # set up rating array
        # get rated item positions & limit to in-model items
        ri_nums = ratings.numbers(vocabulary=self.items, missing="negative")
        ri_mask = ri_nums >= 0
        ri_arr = pa.array(ri_nums, mask=~ri_mask, type=pa.int32())
        n_invalid = ri_arr.null_count
        n_valid = len(ratings) - n_invalid
        trace(_log, "%s: %d of %d rated items in model", query.label, n_valid, len(ratings))

        # convert target item information
        ti_nums = items.numbers(vocabulary=self.items, missing="negative")
        ti_mask = ti_nums >= 0
        ti_arr = pa.array(ti_nums, mask=~ti_mask, type=pa.int32())
        trace(
            _log,
            "%s: attempting to score %d of %d items",
            query.label,
            len(items) - ti_arr.null_count,
            len(items),
        )

        if self.config.explicit:
            ri_vals = ratings.field("rating", "numpy")
            if ri_vals is None:
                raise RuntimeError("explicit-feedback scorer must have ratings")
            ri_vals = ri_vals.astype(np.float32, copy=True)

            # mean-center the rating array
            assert self.item_means is not None
            ri_vals[ri_mask] -= self.item_means[ri_nums[ri_mask]]
            ri_vals = pa.array(ri_vals, mask=~ri_mask, type=pa.float32())

            scores, counts = _accel.knn.score_explicit(
                self.sim_matrix,
                ri_arr,
                ri_vals,
                ti_arr,
                self.config.max_nbrs,
                self.config.min_nbrs,
            )
            scores = scores.to_numpy(zero_copy_only=False, writable=True)
            scores[ti_mask] += self.item_means[ti_nums[ti_mask]]

        else:
            scores, counts = _accel.knn.score_implicit(
                self.sim_matrix, ri_arr, ti_arr, self.config.max_nbrs, self.config.min_nbrs
            )
            scores = scores.to_numpy(zero_copy_only=False, writable=True)

        _log.debug(
            "%s: scored %d items",
            query.label,
            int(np.isfinite(scores).sum()),
        )

        return ItemList(items, scores=scores, nbr_counts=counts)
