import itertools
import math

import numpy as np
import pytest

from scripts.discovery import tail_bound as bound


def test_log_upper_bound_against_exhaustive_subsets():
    # Independently enumerate possible passed sets, and solve for c by
    # interval bisection on the derivative of the squared norm.
    for r in range(2, 9):
        for t in range(2, r + 1):
            costs = []
            for subset in itertools.combinations(range(2, r), r - t):
                margins = [(math.log(r) - math.log(j)) / 0.31 for j in subset]
                lo, hi = 0.0, 10.0
                for _ in range(50):
                    c = (lo + hi) / 2
                    if c > sum(max(0, b - c) for b in margins):
                        hi = c
                    else:
                        lo = c
                costs.append(c * c + sum(max(0, b - c) ** 2 for b in margins))
            assert bound.cost(r, t) == pytest.approx(min(costs), abs=1.0e-10)


def test_reach_threshold_and_reserved_first():
    assert bound.cost(15, 2) == pytest.approx(23.7377185726)
    assert bound.cost(16, 2) == pytest.approx(25.4310671793)
    assert bound.ceiling(15, 25) == 0.5
    assert bound.ceiling(15, 23) < 0.5
    assert bound.ceiling(16, 25) == pytest.approx(1 / 3)
    assert bound.ceiling(1, 1) == 1
    assert bound.ceiling(0, 0) == 0
    for k in range(1, 26):
        assert all(1 / r <= bound.ceiling(r, k) <= 0.5 for r in range(2, k + 1))
    with pytest.raises(ValueError):
        bound.ceiling(12, 11)


def test_weighted_conservation_and_zero_credit():
    rank = np.array([0, 0, 1, 2, 3, 25])
    counts = np.array([23, 25, 23, 25, 25, 25])
    hit = np.array([False, True, True, True, True, True])
    w = np.arange(1.0, 7) / 21
    q = bound.bounds(rank, counts, hit, w, {"even": rank % 2 == 0, "odd": rank % 2 == 1})
    exact = q["exact"]
    assert exact["absent"] == exact["beyond"] == 1
    assert exact["metrics"]["free_tail"] == pytest.approx((3 + (0.5 * (4 + 5 + 6))) / 21)
    assert exact["metrics"]["paid"] == pytest.approx(18 / 21)
    assert exact["metrics"]["retained"] == pytest.approx(20 / 21)
    for k, v in exact["contribution"].items():
        assert v == pytest.approx(q["even"]["contribution"][k] + q["odd"]["contribution"][k])
    assert sum(exact["contribution"].values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        bound.bounds(rank, counts, ~hit, w, {})
