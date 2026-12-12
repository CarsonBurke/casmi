import numpy as np
import pytest

from casmi.models.inverse import selection_work as work


def test_best_relief_per_unit_credit():
    rng = np.random.default_rng(5)
    for _ in range(50):
        d = np.array([1, 1, 1, 0, -1, -1, -1, -1])
        p = rng.random(len(d)) + (d > 0)
        c = rng.random(len(d)) + 0.6 * (d > 0)
        c[0] += 1
        i, j = work._exchange(d, p, c)
        expected = min(
            (p[a] - p[b]) / (c[a] - c[b])
            for a in np.flatnonzero(d > 0)
            for b in np.flatnonzero(d < 0)
            if c[a] > c[b]
        )
        assert (p[i] - p[j]) / (c[i] - c[j]) == pytest.approx(expected)


def test_exact_total_and_all_costs_preserve_obligatory_pilot():
    rng = np.random.default_rng(222)
    off = np.r_[0, 0, np.arange(1, 6) * 100]
    base = np.array([0, 50, 50, 50, 50, 50])
    desired = np.array([0, 80, 90, 40, 25, 15])
    profit = np.zeros(off[-1])
    for a, b, d in zip(off[:-1], off[1:], desired, strict=True):
        profit[a:b] = d / np.arange(1, 1 + b - a)
    for _ in range(30):
        cost = rng.integers(0, 10, size=(off[-1], 4), dtype=np.int32)
        obtained = work.project(off, base, desired, profit, cost)

        def bill(size, cost=cost):
            return np.sum([cost[p : p + w].sum(0) for p, w in zip(off[:-1], size, strict=True)], axis=0)

        assert (bill(obtained) <= bill(base)).all()
        assert obtained.sum() == base.sum()
        assert (obtained >= np.minimum(base, desired)).all()
    np.testing.assert_array_equal(work.project(off, base, desired, profit, np.ones_like(cost)), desired)
    with pytest.raises(ValueError):
        work.project(off, base, desired + 1, profit, cost)


def test_forbidden_axis_can_force_full_restoration():
    off = np.array([0, 4, 8])
    a = np.array([2, 2])
    b = np.array([3, 1])
    cost = np.zeros((8, 1), np.int64)
    cost[2, 0] = 1
    np.testing.assert_array_equal(work.project(off, a, b, np.ones(8), cost), a)
