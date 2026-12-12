"""Literal small populations for exact heads, stratified heads and cyclic offsets."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.discovery import catalogue_strata as test
from scripts.discovery import crossfit_mass as mass


def estimates(n, draws, widths, passes):
    prices = np.linspace(4, -3, n + 1)
    allowed = np.arange(n + 1) < n
    levels = tuple(range(sum(widths) + 1))
    _, _, _, frac, variation = mass.row_stats(prices, n, allowed, levels)
    v, err = test.partition([n], frac[None], variation[None], widths=widths, draws=draws, passes=passes)
    assert err[0] < 2e-14
    p = np.exp(prices)
    return v[0], (p / p.sum())[:-1]


@pytest.mark.parametrize("n", [0, 1, 2, 6, 8, 30, 31, 32])
def test_exhaustive_small_inventories(n):
    v, _ = estimates(n, 32, test.WIDTHS, 24)
    assert not v.any()


@pytest.mark.parametrize(
    "n,draws,widths,passes", [(7, 5, (1, 3), 5), (9, 6, (2, 3), 6), (10, 7, (1, 2, 3), 8)]
)
def test_all_offset_and_subset_combinations(n, draws, widths, passes):
    v, p = estimates(n, draws, widths, passes)
    base, combined, front, tail, cyclic = [], [], [], [], []
    offsets = list(product(*(range(d) for d in widths)))
    begin = np.r_[0, np.cumsum(widths)[:-1]]
    for start in offsets:
        positions = begin + (np.array(start) + np.arange(passes)[:, None]) % np.array(widths)
        amounts = (p[positions] * widths).sum(axis=1)
        front.append(amounts[0])
        cyclic.append(amounts.mean())
    for draw in combinations(range(n), draws):
        samples = [x for x in draw if x >= len(widths)]
        base.append(p[: len(widths)].sum() + (n - len(widths)) * p[samples].mean())
        samples = [x for x in draw if x >= sum(widths)]
        residual = (n - sum(widths)) * p[samples].mean()
        tail.append(residual)
        combined.extend(residual + np.asarray(front))
    assert np.mean(base) == pytest.approx(p.sum())
    assert np.mean(combined) == pytest.approx(p.sum())
    assert np.mean(cyclic) == pytest.approx(p[: sum(widths)].sum())
    np.testing.assert_allclose(v, [np.var(x) for x in (base, combined, front, tail, cyclic)], atol=2e-14)


def test_all_31_leaders_can_overlap_but_leave_an_observed_tail():
    v, p = estimates(33, 32, test.WIDTHS, 24)
    assert v[3] == pytest.approx(2 / 33 * (p[-1] - p[-2]) ** 2, abs=1e-15)
    assert v[1] == pytest.approx(v[2] + v[3])
    with pytest.raises(ValueError, match="invalid partition"):
        estimates(33, 31, test.WIDTHS, 24)


@pytest.mark.parametrize("a,b", [(0.99, 1.01), (0.25, 3), (1e-90, 1.002), (0.83, 9)])
def test_moment_envelope_is_attained_by_extreme_two_point_law(a, b):
    p = (b - 1) / (b - a)
    v = (1 - a) * (b - 1)
    gap = -p * np.log(a) - (1 - p) * np.log(b)
    assert test.log_bound(v, np.log(a)) == pytest.approx(gap, abs=1e-13)


def test_exact_zero_variance_and_log_floor_underflow():
    np.testing.assert_array_equal(test.log_bound([0, 0], [0, -6000.0]), [0, 0])
    assert test.log_bound(1, -6000.0) == pytest.approx(0.5 * (6000.0 - np.log(2.0)))
    with pytest.raises(ValueError, match="impossible moments"):
        test.log_bound(1.0, 0.0)


def test_three_upper_bounds_cover_literal_full_geometry_log_errors():
    # 33 rivals, a 32-draw pool, eight independent rank offsets and one
    # omitted row. All 6,720 × 33 combinations fit in a small dense array.
    n = 33
    prices = np.linspace(2, -3, n + 1)
    _, _, _, f, var = mass.row_stats(prices, n, np.arange(n + 1) < n, test.DEPTHS)
    v, _ = test.partition([n], f[None], var[None])
    raw = np.exp(prices)
    p = raw / raw.sum()
    bounds = test.envelopes(np.array([n]), f[None], var[None], v, np.log(p[-1:]))[0]
    starts = np.r_[0, np.cumsum(test.WIDTHS)[:-1]]
    offsets = np.array(list(product(*(range(d) for d in test.WIDTHS))))
    front = (p[starts + offsets] * test.WIDTHS).sum(axis=1)
    pool = np.arange(n)[:, None] != np.arange(n)

    def residual(start):
        return (n - start) * (pool[:, start:] * p[start:n]).sum(1) / pool[:, start:].sum(1)

    estimates = (
        p[-1] + residual(0),
        p[-1] + p[:8].sum() + residual(8),
        p[-1] + front[:, None] + residual(31),
    )
    for estimate, bound in zip(estimates, bounds, strict=True):
        assert estimate.mean() == pytest.approx(1.0)
        assert 0 <= -np.log(estimate).mean() <= bound
