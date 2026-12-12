"""Exact RR@25 accounting on synthetic, already canonicalized, ordered lists."""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement
from math import sqrt
from statistics import stdev
from string import ascii_uppercase

import numpy as np
import pytest

from scripts.discovery import system_grade as judge


def _row(key=None, rank=None):
    if rank is None:
        return [""] * 25
    rivals = [letter * 14 for letter in ascii_uppercase if letter * 14 != key]
    return rivals[: rank - 1] + [key] + [""] * (25 - rank)


def _rr(key, row):
    assert len(row) == 25 and key
    return Fraction(1, row.index(key) + 1) if key in row else Fraction(0)


def _oracle(cases):
    """Split each key's unit mass among its views, classifying transitions before averaging."""
    counts = Counter(key for key, _, _ in cases)
    totals = dict.fromkeys(("before", "after", "entered", "shared", "displaced", "best", "union"), Fraction())
    for key, old, new in cases:
        weight = Fraction(1, len(counts) * counts[key])
        a, b = _rr(key, old), _rr(key, new)
        totals["before"] += weight * a
        totals["after"] += weight * b
        if a and b:
            totals["shared"] += weight * (b - a)
        elif b:
            totals["entered"] += weight * b
        elif a:
            totals["displaced"] -= weight * a
        # Choosing the better intact list differs from moving a reachable truth to rank one.
        totals["best"] += weight * max(a, b)
        totals["union"] += weight * (key in set(old).union(new))
    assert totals["after"] - totals["before"] == sum(totals[k] for k in ("entered", "shared", "displaced"))
    return totals


def _check(cases):
    expected = _oracle(cases)
    keys, old, new = zip(*cases, strict=True)
    keys = np.asarray(keys)
    _, index, counts = np.unique(keys, return_inverse=True, return_counts=True)
    weights = 1 / (len(counts) * counts[index])

    def grade(rows):
        rankings = np.asarray(rows)
        judge.validate_rankings(rankings, len(keys))
        rr = judge.paid(rankings, keys)
        assert rr.tolist() == [float(_rr(k, row)) for k, row in zip(keys, rows, strict=True)]
        return rr

    a, b = grade(old), grade(new)
    # Minimal historical support makes every entry a genuinely new proposal.
    split = judge.reach(b, a, weights, a > 0, a > 0, np.zeros_like(a))
    actual = {
        "before": weights @ a,
        "after": weights @ b,
        "entered": split["new_credit"],
        "shared": split["order_credit"],
        "displaced": -split["lost_credit"],
        "best": weights @ a + split["gain"],
        "union": weights @ ((a > 0) | (b > 0)),
    }
    assert actual == pytest.approx({k: float(v) for k, v in expected.items()}, abs=1e-14)
    assert split["outside_union_credit"] == pytest.approx(actual["entered"])
    assert split["delta"] == pytest.approx(float(expected["after"] - expected["before"]), abs=1e-14)
    assert weights @ b + split["cost"] == pytest.approx(actual["best"], abs=1e-14)
    return expected


def test_opposite_transitions_for_one_key_and_unreachable_truth():
    a, b, c = ("A" * 14, "B" * 14, "C" * 14)
    cases = [
        (a, _row(), _row(a, 2)),
        (b, _row(b, 1), _row(b, 3)),
        (a, _row(a, 25), _row()),
        (c, _row(), _row()),
    ]
    assert _check(cases) == {
        "before": Fraction(17, 50),
        "after": Fraction(7, 36),
        "entered": Fraction(1, 12),
        "shared": Fraction(-2, 9),
        "displaced": Fraction(-1, 150),
        "best": Fraction(127, 300),
        "union": Fraction(2, 3),
    }


def test_every_paid_rank_transition_including_misses():
    truth = "T" * 14
    rows = [_row(truth, i) for i in range(1, 26)] + [_row()]
    losses = [(truth, old, new) for old, new in combinations_with_replacement(rows, 2)]
    assert _check(losses)["shared"] < 0
    assert _check([(truth, new, old) for _, old, new in losses])["shared"] > 0


def test_entered_truth_can_already_be_in_the_historical_union():
    # The first two views share one key. Only the third requires a new proposal.
    split = judge.reach(
        score=np.array([1, 1 / 2, 1 / 25]),
        control=np.zeros(3),
        weights=np.array([0.25, 0.25, 0.5]),
        retained=np.array([True, False, False]),
        available=np.array([True, True, False]),
        v13=np.zeros(3),
    )
    assert [split[k] for k in ("new_from_retained", "new_pruned", "new_unproposed")] == [1, 1, 1]
    assert split["new_credit"] == pytest.approx(1 / 4 + 1 / 8 + 1 / 50)
    assert split["outside_retained_credit"] == pytest.approx(1 / 8 + 1 / 50)
    assert split["outside_union_credit"] == pytest.approx(1 / 50)


@pytest.mark.parametrize("size", [24, 26])
def test_reject_wrong_slot_budget_even_with_first_hit(size):
    row = ["T" * 14] + [""] * (size - 1)
    with pytest.raises(ValueError, match="ranking shape"):
        judge.validate_rankings(np.asarray([row]), 1)


def test_two_stratum_bootstrap_with_prescribed_family_copies(monkeypatch):
    from scripts.v34 import slate_judge

    # A and B each span both strata with opposite multiplicities. The other
    # 18 families miss in both strata and meet the judges' 20-family minimum.
    family = np.array([0, 0, 1, *range(2, 20), 0, 1, 1, *range(2, 20)])
    member = np.arange(42) < 21
    cells = {"v13_C1C2": member, "c3": ~member}
    scores = {"x": member & (family == 0), "y": ~member & (family == 1), "base": np.zeros(42)}

    class Copies:
        def multinomial(self, n, pvals, size):
            assert (n, size) == (20, 3)
            np.testing.assert_allclose(pvals, 1 / 20)
            return np.pad([[20, 0], [0, 20], [10, 10]], ((0, 0), (0, 18)))

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Copies())
    # Each original stratum has 21 owners. The mixed draw has 30 in each.
    # Store the point and the three paired differences in draw order.
    expected = {
        ("x", "base"): (17 / 210, [0.85, 0, 17 / 30]),
        ("y", "base"): (3 / 210, [0, 0.15, 0.10]),
        ("x", "y"): (1 / 15, [0.85, -0.15, 7 / 15]),
    }
    # Standardizing x and y cancels their class weights. Each dominates
    # one extreme draw, so the two largest maxima coincide at the 95th percentile.
    critical = (19 / 21) / sqrt(7 / 27)
    for module, se in ((judge, "se"), (slate_judge, "paired_se")):
        report = module.intervals(family, cells, scores, list(expected), draws=3)
        assert report["critical"] == pytest.approx(critical, abs=1e-12)
        for (a, b), (point, draws) in expected.items():
            row = report["contrasts"][f"{a} - {b}"]["exact"]
            lo, mid, hi = sorted(draws)
            half = critical * stdev(draws)
            assert row["delta"] == pytest.approx(point, abs=1e-12)
            assert row[se] == pytest.approx(stdev(draws), abs=1e-12)
            assert row["ci95"] == pytest.approx([0.95 * lo + 0.05 * mid, 0.05 * mid + 0.95 * hi], abs=1e-12)
            assert row["simultaneous95"] == pytest.approx([point - half, point + half], abs=1e-12)
