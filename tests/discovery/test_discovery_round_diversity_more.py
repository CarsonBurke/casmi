"""Exhaustive comparison for the subset recurrence and candidate elimination."""

from itertools import combinations

import numpy as np
import pytest

from scripts.discovery import round_diversity_more as more


def test_every_subset_against_dense_reference():
    rng = np.random.default_rng(5687)
    x = rng.standard_normal((9, 246)).astype(np.float32)
    # Four different cases at and below a top-25 tie, including a very
    # large negative score, a close tie across zero, and an unavailable row.
    off = np.array([0, 46, 85, 135, 175, 212, 246], np.int64)
    x[:, 46:85] = 1 + rng.uniform(-0.00002, 0.00002, (9, 39))
    x[:, 85:135] = -1000 + rng.uniform(-0.02, 0.02, (9, 50))
    x[:, 135:175] = rng.uniform(-0.00002, 0.00002, (9, 40))
    x[:, 175:212] = np.arange(37)
    local = np.array([2, 0, 43, 7, 0, -1])
    kept, curve, work = more.profile(x, off, local)
    assert work[0] >= 1
    expected = np.zeros_like(curve)
    standalone = np.zeros((len(local), 9, 3))
    bound = np.zeros_like(curve)
    for mask in range(1, 512):
        members = [k for k in range(9) if mask & (1 << k)]
        row = x[members].mean(0, dtype=np.float64).astype(np.float32)
        count = np.full((len(local), 2), [25, 0])
        for i, j in enumerate(local):
            if j >= 0:
                higher, tied = more.rd.metric.place(row[off[i] : off[i + 1]], row[off[i] + j])
                count[i] = higher.sum(), tied.sum() - 1
        values = more.grade.frozen.credit(*count.T)
        expected[:, len(members) - 1] += values
        if mask in more.MASKS:
            pos = more.MASKS.tolist().index(mask)
            np.testing.assert_array_equal(more.grade.frozen.credit(*kept[:, pos].T), values)
        if len(members) == 1:
            standalone[:, members[0]] = values
    np.testing.assert_allclose(curve, expected / more.SUBSETS[:, None], atol=1e-14)
    for k in range(1, 10):
        bound[:, k - 1] = np.mean([standalone[:, m].max(1) for m in combinations(range(9), k)], axis=0)
    np.testing.assert_allclose(more.oracle(standalone), bound, atol=1e-14)


def test_order_and_once_rounded_tie_scores():
    x = np.random.default_rng(3).normal(size=(9, 30)).astype(np.float32)
    x[:4, 0] = [10**9, 1.0, -(10**9), 1.0]
    prices = more.sparse_means(x)
    for mask, price in zip(more.MASKS, prices, strict=True):
        idx = [j for j in range(9) if mask & 1 << j]
        np.testing.assert_array_equal(price, x[idx].mean(0, dtype=np.float64).astype(np.float32))
    assert len(more.PAIRS) == 11 and sum(more.SUBSETS) == 511


def test_reject_inconsistent_subset_endpoints():
    scores = np.ones((6, len(more.ARMS), 3))
    curve = np.zeros((6, 9, 3))
    with pytest.raises(ValueError, match="subset mismatch"):
        more.opportunity(np.arange(6), scores, curve, np.ones(6))


def test_unpaid_target_still_counts_all_rivals_for_near_far():
    row = np.tile(np.arange(28, dtype=np.float32), (9, 1))
    counts, curve, work = more.matched_profile(row, np.array([0, 28]), np.array([0]))
    assert work[0] == 1
    assert (curve == 0).all()
    assert (counts[0, :, 0] == 27).all()
    near = np.zeros_like(counts)
    near[:, :, 0] = 2
    resolved = more.prior.near.parts(np.ones((1, len(more.ARMS))), counts, near)
    assert (resolved["far"] == 0).all()
