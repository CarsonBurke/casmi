"""Synthetic draws only."""

import math
from itertools import product

import pytest

from scripts.v34.family_monitor import FamilyMonitor


def batch(prefix, n, delta):
    return {f"{prefix}-{i}": delta for i in range(n)}


@pytest.mark.parametrize(("delta", "verdict"), [(1, "gain"), (-1, "loss")])
def test_crossing_matches_literal_mixture_and_stops(delta, verdict):
    # At alpha .05, a single comparison needs wealth 40 in either direction.
    def wealth(n):
        return sum((1 + b) ** n for b in (0.9, 0.5, 0.25, 0.125, 0.0625, 0.03125)) / 6

    assert wealth(8) < 40 < wealth(9) < 80
    draws = [batch("a", 7, delta), batch("ties", 20, 0), batch("b", 2, delta), batch("c", 2, -delta)]
    for slots, expected in [(1, verdict), (2, "abstain")]:
        monitor = FamilyMonitor(comparisons=slots, exposed=[])
        monitor.register("pair", draws)
        assert [monitor.disclose("pair", d) for d in draws[:3]] == ["abstain", "abstain", expected]
        if expected == verdict:
            with pytest.raises(ValueError, match="inactive"):
                monitor.disclose("pair", draws[3])


def test_optional_stopping_exact_fair_sign_null():
    # Enumerate every stream, reporting the first direction in either tail.
    hits = 0
    for path in product((-1, 1), repeat=10):
        monitor = FamilyMonitor(comparisons=1, exposed=[], alpha=0.1)
        draws = [{str(i): path[i], str(i + 1): path[i + 1]} for i in range(0, 10, 2)]
        monitor.register("pair", draws)
        hits += any(monitor.disclose("pair", d) != "abstain" for d in draws)
    assert 0 < hits / 1024 <= 0.1


def test_abandonment_spends_slot_and_families_and_resets_evidence():
    monitor = FamilyMonitor(comparisons=2, exposed=["old"])
    for bad in ([], [["old", "x"]], [["x"]], [["x", "x"]], [["x", "y"], ["y", "z"]]):
        with pytest.raises(ValueError):
            monitor.register("first", bad)
    a, b, c = (batch(k, 8, 1) for k in "abc")
    monitor.register("first", [a, b])
    assert monitor.disclose("first", a) == "abstain"
    for used in (a, b):
        with pytest.raises(ValueError, match="fresh"):
            monitor.register("second", [used])
    with pytest.raises(ValueError, match="receipt"):
        monitor.register("first", [c])
    monitor.register("second", [c])
    with pytest.raises(ValueError, match="inactive"):
        monitor.disclose("first", b)
    assert monitor.disclose("second", c) == "abstain"
    with pytest.raises(ValueError, match="inactive"):
        monitor.disclose("second", c)
    with pytest.raises(ValueError, match="exhausted"):
        monitor.register("third", [batch("d", 8, 1)])


@pytest.mark.parametrize("bad", [math.nan, math.inf, 1.01, -1.01, True, "0", None])
def test_bad_grade_closes_without_row_feedback(bad):
    monitor = FamilyMonitor(comparisons=1, exposed=[])
    monitor.register("pair", [["secret", "other"]])
    with pytest.raises(ValueError, match="finite") as exc:
        monitor.disclose("pair", {"secret": bad, "other": 0})
    assert "secret" not in str(exc.value)
    with pytest.raises(ValueError, match="inactive"):
        monitor.disclose("pair", {"secret": 1, "other": 1})


def test_no_partial_or_reordered_batches():
    for wrong in ({"a": 0}, {"c": 1, "d": 1}, {"a": 0, "b": 1, "c": 0}):
        monitor = FamilyMonitor(comparisons=1, exposed=[])
        monitor.register("pair", [["a", "b"], ["c", "d"]])
        with pytest.raises(ValueError, match="batch"):
            monitor.disclose("pair", wrong)


@pytest.mark.parametrize(("slots", "alpha"), [(0, 0.1), (1.5, 0.1), (1, 0), (1, 1), (1, math.nan)])
def test_budget_validation(slots, alpha):
    with pytest.raises(ValueError):
        FamilyMonitor(comparisons=slots, alpha=alpha, exposed=[])


def test_magnitude_matters_even_when_most_families_improve():
    # Counting signs would favour the trial despite the larger paired losses.
    changes = batch("small", 100, 0.01) | batch("large", 30, -0.5)
    monitor = FamilyMonitor(comparisons=1, exposed=[])
    monitor.register("pair", [changes])
    assert monitor.disclose("pair", changes) == "loss"
