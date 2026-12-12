import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from casmi.inverse import selection_budget as budget


def test_rank_credit_integral_bounds_known_gaussian():
    # Rank 1 incumbent at unit weight, rank 2..25 tied at .4.
    pilot = np.log(np.r_[1.0, np.full(24, 0.4)])
    knot = np.unique(np.r_[np.linspace(np.log(0.4), 5, 151), 0.0, np.inf])
    mean = np.log([0.7, 0.55, 0.4])
    sigma = 0.85
    y = budget._integrate(knot, pilot, mean, sigma)

    def survival(i, t):
        return ndtr((mean[i] - np.log(t)) / sigma - 0.5 * sigma)

    for j in range(3):

        def reward(t, known, j=j):
            counts = np.ones(1)
            for k in range(j):
                p = survival(k, t)
                counts = np.convolve(counts, [1 - p, p])
            return survival(j, t) * (counts @ (1 / (known + 1 + np.arange(len(counts)))))

        result = quad(reward, 0.4, 1, args=(1,))[0] + quad(reward, 1, np.inf, args=(0,))[0]
        direct, lo, hi = y[j]
        assert lo - 1e-10 <= result <= hi + 1e-10
        assert hi - lo <= 0.005 and direct + 1e-12 >= hi
        if not j:
            assert direct == pytest.approx(result)


def test_observed_shift_and_monotonicity():
    prior = -np.arange(50, dtype=float) / 5
    d = np.sin(np.arange(25, dtype=float))
    tail = np.logaddexp.reduce(prior[25:])
    direct, lo, hi = budget.values(prior, d, tail).T
    assert np.all(lo <= hi + 1e-12) and np.all(hi <= direct + 1e-12)
    assert np.all(np.diff(lo) <= 0) and np.all(np.diff(hi) <= 0)
    equivalent = budget.values(prior + 20, d - 14, tail + 20)
    np.testing.assert_allclose(equivalent, np.array([direct, lo, hi]).T, atol=1e-11)
    assert not budget.values(prior, np.zeros(25), tail).any()
    with pytest.raises(ValueError):
        budget.values(prior[::-1], d, tail)


def test_global_choice_including_unknown_tail_and_ties():
    merit = np.array([3, 1, 0, 3, 2, 0.0], float)
    mass = np.array([5, 4, 3, 4, 3, 2.0], float)
    off = np.array([0, 3, 3, 6])
    for k, expected in enumerate(
        ([0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 0, 2], [2, 0, 2], [3, 0, 2], [3, 0, 3])
    ):
        assert budget.allocate(off, merit, mass, k).tolist() == expected
    with pytest.raises(ValueError):
        budget.allocate(off, -merit, mass, 2)


def test_root_confidence_spends_exact_slot_total():
    width = np.array([0, 3, 45, 200, 850, 50000])
    depth = budget.confidence(width, np.log([1.0, 1.0, 0.1, 0.02, 0.1, 0.02]))
    assert depth.sum() == np.minimum(128, width).sum()
    assert np.all(depth <= width) and np.all(depth >= np.minimum(32, width))
    assert depth[-1] > depth[-2]
