# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd

import hypothesis.strategies as st
from hypothesis import given
from pytest import approx, mark, raises, warns

from lenskit.data import ItemList
from lenskit.metrics import call_metric
from lenskit.metrics.ranking import NDCG, LogRankWeight, SignedNDCG
from lenskit.metrics.ranking._dcg import array_dcg, fixed_dcg
from lenskit.testing import integer_ids


def test_ndcg_empty():
    recs = ItemList(ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth) == approx(0.0)


def test_ndcg_empty_truth_warns_and_returns_nan():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList(ordered=True)

    with warns(UserWarning):
        val = call_metric(NDCG, recs, truth, gain="rating")

    assert np.isnan(val)


def test_ndcg_no_match():
    recs = ItemList([4], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth) == approx(0.0)


def test_ndcg_perfect():
    recs = ItemList([2, 3, 1], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth) == approx(1.0)


def test_ndcg_perfect_n_short():
    recs = ItemList([2, 3, 1], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth, n=2) == approx(1.0)
    assert call_metric(NDCG, recs[:2], truth, n=2) == approx(1.0)


def test_ndcg_perfect_k_short():
    recs = ItemList([2, 3, 1], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    with warns(DeprecationWarning):
        assert call_metric(NDCG, recs, truth, k=2) == approx(1.0)
    with warns(DeprecationWarning):
        assert call_metric(NDCG, recs[:2], truth, k=2) == approx(1.0)


def test_ndcg_shorter_not_best():
    recs = ItemList([1, 2], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    b_ideal = fixed_dcg(3)
    r_ideal = array_dcg(np.array([5.0, 4.0, 3.0]))
    assert call_metric(NDCG, recs, truth) == approx(fixed_dcg(2) / b_ideal)
    assert call_metric(NDCG, recs, truth, n=2) == approx(1.0)
    assert call_metric(NDCG, recs, truth, gain="rating") == approx(
        array_dcg(np.array([3.0, 5.0])) / r_ideal
    )


def test_ndcg_perfect_k():
    recs = ItemList([2, 3], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth, n=2) == approx(1.0)


def test_ndcg_perfect_k_norate():
    recs = ItemList([1, 3], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth, n=2) == approx(1.0)


def test_ndcg_almost_perfect_k_gain():
    recs = ItemList([1, 3], ordered=True)
    truth = ItemList([1, 2, 3], rating=[3.0, 5.0, 4.0])
    assert call_metric(NDCG, recs, truth, n=2, gain="rating") == approx(
        array_dcg(np.array([3.0, 4.0])) / array_dcg(np.array([5.0, 4.0]))
    )


@given(
    st.lists(integer_ids(), min_size=1, max_size=100, unique=True),
    st.integers(1, 100),
)
def test_ndcg_alt_discount(items, n):
    rng = np.random.default_rng()
    picked = rng.choice(items, size=max(len(items) // 2, 1), replace=False)
    recs = ItemList(items, ordered=True)
    truth = ItemList(picked)

    mv_weighted = call_metric(NDCG, recs, truth, n=n)
    mv_legacy = call_metric(NDCG, recs, truth, n=n, discount=np.log2)

    try:
        assert mv_weighted == approx(mv_legacy)
    except Exception as e:
        e.add_note(f"recs: {recs}")
        e.add_note(f"truth: {truth}")
        raise e


@mark.parametrize(
    "ratings, expected_ndcg",
    [
        ([-1, -2, -3, -4, -5], 0.0),  # all negative
        ([-6, -2, 3, 1, -3], 0.5982),  # mixed
    ],
)
def test_ndcg_negative_gains(ratings, expected_ndcg):
    recs = ItemList([1, 2, 3, 4, 5], ordered=True)
    truth = ItemList([1, 2, 3, 4, 5], rating=ratings)
    val = call_metric(NDCG, recs, truth, gain="rating")
    assert val == approx(expected_ndcg, rel=1e-3)


def test_ndcg_missing_gain_raises():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 3])

    with raises(KeyError, match="test items have no field rating"):
        call_metric(NDCG, recs, truth, gain="rating")


def test_ndcg_null_gains_ignored():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 2, 3], rating=[0.5, None, 3])

    val = call_metric(NDCG, recs, truth, gain="rating")
    expected = array_dcg(np.array([0.5, 0, 3])) / array_dcg(np.array([3, 0.5, 0]))
    assert val == approx(expected)


def test_ndcg_all_null_gains_returns_nan():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 2, 3], rating=[None, None, None])

    val = call_metric(NDCG, recs, truth, gain="rating")

    assert np.isnan(val)


# Verbatim copy of sndcg_at_k from the authors' reference implementation:
# https://github.com/goldtan/sign-aware-evaluation/blob/06fe6b6fc36b/eval/metrics.py
def sndcg_at_k(topk_items, pos_items, neg_items, k=20, gamma=1.0):
    """Signed NDCG@K: pos items contribute +1, neg items contribute -gamma."""
    sdcg = 0.0
    for i, item in enumerate(topk_items[:k]):
        discount = 1.0 / np.log2(i + 2)
        if item in pos_items:
            sdcg += 1.0 * discount
        elif item in neg_items:
            sdcg -= gamma * discount
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(pos_items), k)))
    return sdcg / idcg if idcg > 0 else 0.0


def test_ndcg_unclipped_negative_gains():
    recs = ItemList([1, 2, 3, 4, 5], ordered=True)
    truth = ItemList([1, 2, 3, 4, 6], signed=[1.0, -1.0, 1.0, -1.0, 1.0])

    val = call_metric(SignedNDCG, recs, truth, gain="signed")
    assert val == approx((1 / np.log2(3) - 0.5) / (2 + 1 / np.log2(3)))

    clipped = call_metric(NDCG, recs, truth, gain="signed")
    assert clipped == approx((1 + 1 / np.log2(3)) / (2 + 1 / np.log2(3)))


def test_ndcg_unclipped_no_positives_is_zero():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 2], signed=[-1.0, -1.0])
    assert call_metric(SignedNDCG, recs, truth, gain="signed") == approx(0.0)


def test_ndcg_unclipped_below_minus_one():
    recs = ItemList([1, 2, 3, 4], ordered=True)
    truth = ItemList([1, 2, 3, 9], signed=[-1.0, -1.0, -1.0, 1.0])
    assert call_metric(SignedNDCG, recs, truth, gain="signed") < -1


@st.composite
def signed_lists(draw):
    items = draw(st.lists(integer_ids(), min_size=1, max_size=100, unique=True))
    order = draw(st.permutations(items))
    n_recs = draw(st.integers(0, len(items)))
    test_items = draw(st.lists(st.sampled_from(items), min_size=1, unique=True))
    signs = draw(
        st.lists(st.sampled_from([-1, 0, 1]), min_size=len(test_items), max_size=len(test_items))
    )
    recs = ItemList(order[:n_recs], ordered=True)
    return recs, test_items, signs


@given(signed_lists(), st.integers(1, 100), st.floats(0, 10, allow_nan=False))
def test_ndcg_unclipped_matches_signed_ndcg_reference(lists, n, gamma):
    recs, test_items, signs = lists
    gains = [1.0 if s > 0 else (-gamma if s < 0 else 0.0) for s in signs]
    truth = ItemList(test_items, signed=gains)
    pos = {i for i, s in zip(test_items, signs) if s > 0}
    neg = {i for i, s in zip(test_items, signs) if s < 0}

    val = call_metric(SignedNDCG, recs, truth, n=n, gain="signed", weight=LogRankWeight(offset=1))
    assert val == approx(sndcg_at_k(recs.ids().tolist(), pos, neg, k=n, gamma=gamma))


@given(signed_lists(), st.one_of(st.none(), st.integers(1, 100)))
def test_ndcg_unclipped_without_negatives_is_binary_ndcg(lists, n):
    recs, test_items, signs = lists
    gains = [1.0 if s > 0 else 0.0 for s in signs]
    truth = ItemList(test_items, signed=gains)
    positives = ItemList([i for i, s in zip(test_items, signs) if s > 0])

    val = call_metric(SignedNDCG, recs, truth, n=n, gain="signed")
    if len(positives):
        assert val == approx(call_metric(NDCG, recs, positives, n=n))
    else:
        assert val == approx(0.0)


def test_signed_ndcg_label():
    assert SignedNDCG(gain="signed").label == "SignedNDCG"
    assert SignedNDCG(10, gain="signed").label == "SignedNDCG@10"


def test_signed_ndcg_matches_unclipped_ndcg():
    recs = ItemList([1, 2, 3, 4, 5], ordered=True)
    truth = ItemList([1, 2, 3, 4, 6], signed=[1.0, -1.0, 1.0, -1.0, 1.0])
    expected = NDCG(gain="signed", _clip_negative=False).measure_list(recs, truth)
    assert SignedNDCG(gain="signed").measure_list(recs, truth) == approx(expected)
