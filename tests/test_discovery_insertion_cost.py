from itertools import combinations
from math import fsum

import pytest

from scripts.discovery.insertion_cost import insertion_curve, optimal_merge


def rr(order, masses):
    return fsum(masses[key] / r for r, key in enumerate(order[:25], 1))


@pytest.mark.parametrize("size", [0, 4, 24, 25])
def test_every_rank_against_direct_rescore(size):
    direct = {str(i): (i % 5 + 1) / 100 for i in range(size)}
    keys = list(direct)
    curve = insertion_curve(direct, 0.08)
    assert len(curve) == min(25, size + 1)
    for i, row in enumerate(curve):
        merged = keys[:i] + ["new"] + keys[i:]
        assert row.rank == i + 1
        assert row.outside == pytest.approx(1 - fsum(direct.values()))
        assert row.delta == pytest.approx(rr(merged, direct | {"new": 0.08}) - rr(keys, direct))
        assert rr(merged, direct | {"new": row.break_even}) == pytest.approx(rr(keys, direct))
    assert curve[-1].cost == (0.05 / 25 if size == 25 else 0)
    assert optimal_merge(direct, {"new": 0.08}).delta == pytest.approx(max(0, *(x.delta for x in curve)))


def test_equal_masses_at_cutoff_and_no_outside_mass():
    direct = {str(i): 0.03 for i in range(25)}
    assert all(x.break_even == 0.03 and x.delta == 0 for x in insertion_curve(direct, 0.03))
    assert optimal_merge(direct, {"new": 0.03}).keys == tuple(direct)
    certain = {str(i): 0.04 for i in range(25)}
    assert all(x.outside == 0 and x.delta < 0 for x in insertion_curve(certain))


def orders(direct, menu):
    for count in range(len(menu) + 1):
        length = min(25, len(direct) + count)
        for selected in combinations(menu, count):
            for slots in combinations(range(length), count):
                old, new = iter(direct), iter(selected)
                yield tuple(next(new if i in slots else old) for i in range(length))


@pytest.mark.parametrize("size", [0, 3, 25])
def test_worst_case_merge_against_all_orders_and_residual_vertices(size):
    direct = {str(i): 0.01 for i in range(size)}
    menu = {"weak": 0.001, "second": 0.16, "third": 0.19}
    floors = direct | menu
    residual = 1 - fsum(floors.values())
    scenarios = [floors | {key: floors.get(key, 0) + residual} for key in (*menu, "outside")]
    plan = optimal_merge(direct, menu)
    oracle = {order: min(rr(order, s) for s in scenarios) for order in orders(direct, menu)}
    assert plan.baseline == pytest.approx(rr(tuple(direct), direct))
    assert plan.delta == pytest.approx(max(oracle.values()) - plan.baseline)
    assert oracle[plan.keys] == pytest.approx(max(oracle.values()))
    assert plan.keys[:2] == ("second", "third")


def test_full_menu_can_displace_every_key():
    direct = {str(i): 0.01 for i in range(25)}
    menu = {f"m{i}": 0.03 for i in range(25)}
    assert optimal_merge(direct, menu).keys == tuple(menu)


@pytest.mark.parametrize("p", [-0.1, float("nan"), float("inf"), 0.201])
def test_invalid_probability(p):
    with pytest.raises(ValueError):
        insertion_curve({"a": 0.8}, p)
    with pytest.raises(ValueError):
        optimal_merge({"a": 0.8}, {"b": p})


def test_overlap_and_oversize():
    with pytest.raises(ValueError):
        optimal_merge({"a": 0.1}, {"a": 0.1})
    with pytest.raises(ValueError):
        optimal_merge({}, {str(i): 0 for i in range(26)})
