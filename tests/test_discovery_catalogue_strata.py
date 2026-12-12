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
