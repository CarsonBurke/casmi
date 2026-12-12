"""Canonical key, channel and fixed-support regression checks on synthetic rankings."""

import math

import numpy as np
import pytest

from scripts.discovery.incumbent_transfer import (
    Donor,
    component_orders,
    decomposition,
    donor,
    grade,
    marginals,
    price_orders,
    rr25,
    switches,
)


def example():
    return Donor(
        ["b", "e", "y", "a", "x"],
        {"b", "e", "a"},
        {"a": (1, 0, 4, 1), "b": (2, 1, 1, 0), "e": (4, None, 3, 3)},
        1.6,
        0.9,
        0,
    )


def test_pattern_order_interactions_are_separable_and_keep_nonoverlap_in_place():
    base = ["x", "z", "a", "y", "b"]
    orders = switches(base, example())
    assert orders["base"] == base
    assert orders["pattern"] == ["a", "z", "x", "b", "y"]
    assert orders["hyp"] == ["x", "z", "b", "y", "a"]
    assert orders["member"] == ["y", "z", "a", "x", "b"]
    assert orders["full"] == ["b", "z", "y", "a", "x"]
    assert all(sorted(o) == sorted(base) and o[1] == "z" for o in orders.values())
    with pytest.raises(ValueError, match="duplicate canonical"):
        switches(base + ["x"], example())


def test_tail_must_be_permuted_before_cut_and_shared_truth_never_required():
    base = ["x"] + [str(i) for i in range(24)] + ["b"]
    orders = switches(base, example())
    assert rr25(base, "b") == 0 and rr25(orders["full"], "b") == 1
    assert rr25(orders["full"], "e") == rr25(orders["full"], "x") == 0
    assert rr25(orders["full"], "23") == 1 / 25


def test_odds_before_dedup_first_alias_wins_and_wrong_issue_fails():
    rows = [
        ("a", math.log(0.5), True, 12, 0.0, 0.0, 0.0),
        ("b", math.log(0.3), False, 2, 0.0, 0.0, 0.0),
        ("a", math.log(0.2), False, -22, 1.0, 1.0, 1.0),
    ]
    hist = donor(rows, ["a", "b"], 0.45)
    assert hist.order == ["a", "b"] and hist.hyp == {"a"} and hist.duplicates == 1
    assert hist.odds == pytest.approx(0)
    assert hist.f0_term == pytest.approx(0.9)
    with pytest.raises(ValueError, match="literal"):
        donor(rows, ["b", "a"], 0.45)
    with pytest.raises(ValueError, match="head mass"):
        donor(rows[:2], ["a", "b"], 0.45)


def test_odds_only_price_native_channels_and_leave_empty_untouched():
    hist = example()
    keys = ["m", "z", "h", "g"]
    scores = np.array([50.0, 49.0, -20.0, -22.0])
    orders, active = price_orders(keys, scores, {"m", "z"}, hist)
    assert active and orders["odds"][0] == "h"
    for order in orders.values():
        assert [k for k in order if k in {"m", "z"}] == ["m", "z"]
        assert [k for k in order if k in {"h", "g"}] == ["h", "g"]
    frozen, active = price_orders(keys, scores, set(), hist)
    assert not active and all(v == keys for v in frozen.values())
    blank = donor((), [], 0.45)
    frozen, active = price_orders(keys, scores, {"m"}, blank)
    assert not active and all(v == keys for v in frozen.values())


def test_component_interventions_share_exactly_the_measured_slots():
    keys = ["a", "x", "b", "e"]
    orders, measured, matched = component_orders(keys, example())
    assert measured == [0, 2, 3] and matched == [0, 2]
    assert orders["aprime"] == orders["f0"] == orders["v13_matched"] == ["b", "x", "a", "e"]
    assert orders["q"] == orders["pmi"] == keys
    assert orders["f0_all"] == ["e", "x", "b", "a"]


def test_credit_adds_exactly_and_residual_uses_the_full_denominator():
    keys = ["x", "z", "a", "y", "b"]
    truth = ["b", "e", "z", "absent"]
    rr, events = grade([(keys, np.arange(5, 0, -1), {"x", "y"})] * 4, [example()] * 4, truth)
    contrasts = marginals(rr)
    np.testing.assert_allclose(sum(rr[a] - rr[b] for a, b in contrasts), rr["full"] - rr["base"])
    data = decomposition(rr, events, np.ones(4, dtype=bool))
    assert data["shared"]["n"] == data["neither"]["n"] == 1
    assert data["recipient_only"]["residual"] == -0.125
    assert data["donor_only"]["residual"] == 0.125
