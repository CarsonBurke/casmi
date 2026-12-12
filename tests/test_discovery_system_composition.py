"""Tiny finite populations checking sharpness without any grading archive."""

from fractions import Fraction
from itertools import product

import pytest

from scripts.discovery.system_composition import (
    Count,
    ScanTotals,
    decompose,
    overlap_interval,
    reverse,
    unrestricted,
)


def test_unrestricted_stratum_mass_is_attainable_at_both_extremes():
    low, high = Fraction(1, 4), Fraction(2, 3)
    assert unrestricted(Count(10, 1), low, high) == 6
    assert unrestricted(Count(10, 9), low, high) == 7
    assert unrestricted(Count(10, 6), low, high) == 0
    assert unrestricted(Count(10, 0), Fraction(0), high) == 0
    assert unrestricted(Count(10, 10), low, Fraction(1)) == 0
    # Pooled agreement can hide opposite stratum deviations.
    assert unrestricted(Count(20, 10), low, high) == 0


def test_scan_hits_constrained_by_class_have_sharp_integer_endpoints():
    # Stratum 1 has at most one multiple hit and stratum 2 at most one single hit.
    source = ScanTotals.from_cells({"a": Count(5, 3), "b": Count(4, 2)}, {"a": 1, "b": 3})
    assert source.feasible == (2, 4)
    for single in (0, 1, 5, 8, 9):
        reachable = [
            (Fraction(h, 5) * single + Fraction(5 - h, 4) * (9 - single)) / 9
            for a, b in product(range(2, 4), range(2))
            for h in [a + b]
        ]
        bounds = tuple(p for p, _ in source.standardize(single, 9))
        assert bounds == (min(reachable), max(reachable))
        result = decompose(Count(9, 5), Count(9, 2), bounds)
        for mix, within in zip(result["composition"], reversed(result["residual"]), strict=True):
            assert mix + within == Fraction(-1, 3)


@pytest.mark.parametrize("rates", [(0, 0), (1, 0), (0, 1), (1, 1), (Fraction(1, 3), Fraction(1, 2))])
@pytest.mark.parametrize("extra", [{}, {"new_hits": (1, 2), "single_hits": (0, 1)}])
def test_overlap_endpoints_against_literal_fractional_allocation(rates, extra):
    # All observed counts are integers. Counterfactual cell masses use
    # multiples of 1/6, which span these rational margins exactly.
    for hits in range(7):
        expected = set()
        for x in range(1, 4):
            # 3 singles, 3 multiples. 4 old, 2 new instrument owners.
            a, b = x * rates[0], (4 - x) * rates[1]
            for scaled in range(6 * (3 - x) + 1):
                u = Fraction(scaled, 6)
                v = hits - a - b - u
                if not 0 <= v <= x - 1:
                    continue
                if extra and not (1 <= u + v <= 2 and 0 <= a + u <= 1):
                    continue
                expected.add(x)
        interval = overlap_interval(Count(6, hits), 3, 2, rates, **extra)
        actual = set() if interval is None else set(range(interval[0], interval[1] + 1))
        assert actual == expected


def test_invalid_counts_and_absent_scan_support_rejected():
    with pytest.raises(ValueError, match="invalid owner"):
        Count(1, 2)
    with pytest.raises(ValueError, match="missing source"):
        ScanTotals.from_cells({"a": Count(10, 2)}, {"a": 0})
    with pytest.raises(ValueError, match="invalid scan"):
        ScanTotals.from_cells({"a": Count(10, 2)}, {"a": 11})
    with pytest.raises(ValueError, match="invalid target"):
        overlap_interval(Count(4, 2), 5, 0, (1, 0))


@pytest.mark.parametrize("bounds", [(0, 3), (1, 2), (0, 0), (3, 3)])
def test_reverse_largest_cell_decline_matches_all_hit_allocations(bounds):
    old = ScanTotals(5, 4, 4, (1, 3))
    new = ScanTotals(3, 5, 3, bounds)
    result = reverse(old, new)
    witnesses = [
        (max(Fraction(h, 5) - Fraction(z, 3), Fraction(4 - h, 4) - Fraction(3 - z, 5)), h, z)
        for h, z in product(range(1, 4), range(bounds[0], bounds[1] + 1))
    ]
    assert (result["smallest_maximum_decline"], *result["witness_single_hits"]) == min(witnesses)
    for mix, within in zip(result["composition"], reversed(result["residual"]), strict=True):
        assert mix + within == Fraction(3, 8) - Fraction(4, 9)
