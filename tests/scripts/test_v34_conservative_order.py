"""Synthetic fixed-slate decisions, with no fitted scores or answer roster."""

from fractions import Fraction
from itertools import permutations

import pytest

from scripts.v34.conservative_order import Posterior, conservative_order


def test_positive_average_hides_a_loss():
    rows = [Posterior({"b": 0.8, "a": 0.1}, 0.1), Posterior({"a": 0.3, "b": 0.1}, 0.6)]
    result = conservative_order(("a", "b"), [("b", "a")], rows)
    (step,) = result.steps
    assert step.gains == pytest.approx((0.35, -0.1))
    assert sum(step.gains) > 0
    assert not step.accepted
    assert result.order == ("a", "b")
    assert result.worst_gain_vs_baseline == 0


def test_compare_against_last_acceptance_and_recompute_final_bound():
    rows = [Posterior(dict(a=0.1, b=0.6, c=0.3), 0), Posterior(dict(a=0.1, b=0.3, c=0.6), 0)]
    # CBA beats ABC for both members but damages BCA for the first.
    orders = [tuple(s) for s in ("bac", "bca", "cba", "bca")]
    result = conservative_order(tuple("abc"), iter(orders), iter(rows))
    assert [step.accepted for step in result.steps] == [True, True, False, False]
    assert result.steps[2].gains == pytest.approx((-0.15, 0.15))
    assert result.steps[3].gains == (0, 0)
    assert result.order == tuple("bca")
    assert result.worst_gain_vs_baseline == pytest.approx(0.1 + 0.5 / 6)
    assert result.worst_gain_vs_baseline > sum(step.worst_gain for step in result.steps[:2])


def test_cutoff_and_outside_are_zero_credit():
    keys = tuple(map(str, range(27)))
    mass = dict.fromkeys(keys, 0.0)
    mass.update({"24": 0.1, "25": 0.3, "26": 0.2})
    tail_swap = keys[:25] + ("26", "25")
    promote = keys[:24] + ("25", "24", "26")
    result = conservative_order(keys, [tail_swap, promote], [Posterior(mass, 0.4)])
    assert result.steps[0].worst_gain == 0
    assert result.order == promote
    assert result.worst_gain_vs_baseline == pytest.approx(0.2 / 25)


def test_all_small_orders_against_exact_expectations():
    keys = ("x", "y", "z", "w")
    rows = [
        Posterior(dict(zip(keys, p, strict=True)), 0.125)
        for p in ((0.125, 0.25, 0.5, 0), (0.25, 0.125, 0.125, 0.375))
    ]

    def expected(row, order):
        return sum(Fraction(row.mass[k]) / rank for rank, k in enumerate(order, 1))

    for baseline in permutations(keys):
        for trial in permutations(keys):
            gain = min(expected(row, trial) - expected(row, baseline) for row in rows)
            decision = conservative_order(baseline, [trial], rows)
            assert decision.steps[0].worst_gain == float(gain)
            assert decision.order == (trial if gain > 0 else baseline)


def test_outside_only_abstains_even_on_empty_slate():
    for keys in [(), ("a", "b")]:
        row = Posterior(dict.fromkeys(keys, 0.0), 1)
        result = conservative_order(keys, [keys[::-1]], [row])
        assert result.order == keys
        assert not result.steps[0].accepted


@pytest.mark.parametrize(
    "row",
    [
        Posterior({"a": 0.5}, 0.5),
        Posterior({"a": 0.5, "c": 0.5}, 0),
        Posterior({"a": 0.5, "b": 0.4}, 0),
        Posterior({"a": 0.5, "b": 0.5}, 0.1),
        Posterior({"a": -0.1, "b": 0.6}, 0.5),
        Posterior({"a": 0.6, "b": 0.5}, -0.1),
        Posterior({"a": float("nan"), "b": 0.5}, 0.5),
        Posterior({"a": 0.5, "b": 0.5}, float("inf")),
    ],
)
def test_invalid_member_fails_closed(row):
    with pytest.raises(ValueError):
        conservative_order(("a", "b"), [], [Posterior(dict(a=0.5, b=0.5), 0), row])


def test_require_ensemble_and_permutations():
    keys = ("a", "b")
    rows = [Posterior(dict(a=0.5, b=0.5), 0)]
    with pytest.raises(ValueError, match="empty"):
        conservative_order(keys, [], [])
    with pytest.raises(ValueError, match="distinct"):
        conservative_order(keys + ("a",), [], rows)
    for bad in [("a",), ("a", "a"), ("a", "c"), ("b", "a", "a")]:
        with pytest.raises(ValueError, match="permute"):
            conservative_order(keys, [bad], rows)


def test_one_indifferent_member_vetoes_an_otherwise_profitable_swap():
    rows = [Posterior({"x": 0, "y": 1}, 0), Posterior({"x": 0.25, "y": 0.25}, 0.5)]
    result = conservative_order(("x", "y"), [("y", "x")], rows)
    assert result.steps[0].gains == (0.5, 0)
    assert result.order == ("x", "y")
