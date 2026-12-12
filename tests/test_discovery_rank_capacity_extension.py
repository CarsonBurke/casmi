"""Synthetic checks for preserving previous victories on a fixed panel."""

import numpy as np
import pytest

from scripts.discovery import rank_capacity as cap
from scripts.discovery import rank_capacity_extension as ext


def toy():
    # Keeping firsts A and B requires positive prices on coordinates 6 and 22.
    # Two distinct rivals on C dominate C in both. The product can change this.
    x = np.zeros((7, 29))
    x[:, [6, 22]] = [[1, 0], [0, 0], [0, 1], [0, 0], [0, 0], [1, 1], [2, 2]]
    y = np.array([0, 2, 4, 4])
    other = np.array([1, 3, 5, 6])
    q = np.array([0, 1, 2, 2])
    panel = dict(
        active=np.ones(3, bool),
        lib=np.array([0, 0, 0]),
        member=np.array([True, True, False]),
        writer=np.array([False, False, True]),
        weight=np.full(3, 1.0 / 3),
        rr=np.array([1.0, 1.0, 1 / 3]),
        held=x.sum(axis=1),
    )
    return panel, (cap.Differences(x, y, other), cap.Differences(ext.augmented(x), y, other)), q


def test_conflicting_target_edges_charge_only_their_disjoint_minimum():
    p, d, q = toy()
    result = ext.protect(p, d, q, deadline=float("inf"))
    assert all(v == {"status": "feasible", "paid": True} for v in result["joint"])
    c = result["cohorts"]["all"]
    assert c["resolved"] == c["resolved_paid"] == 1
    assert c["original"]["blocked_histogram"] == [0, 1, 0, 0, 0]
    assert c["original"]["loss_floor"] == pytest.approx(float(cap.tie_loss(2)) / 3)
    assert c["product"]["feasible_paid"] == 1
    assert c["product"]["loss_floor"] == 0
    assert result["cohorts"]["writer"] == c
    assert result["cohorts"]["member"]["rank_loss"] == 0


def test_library_boundaries_prevent_false_conflict():
    p, d, q = toy()
    p["lib"][-1] = 1
    result = ext.protect(p, d, q, deadline=float("inf"))["cohorts"]["all"]
    assert result["original"]["feasible_paid"] == 1
    assert result["resolved"] == 0


def test_conflicts_can_span_libraries_among_previous_winners():
    p, d, q = toy()
    p["lib"][-1] = 1
    p["held"][-2:] *= -1
    p["rr"][:] = 1
    result = ext.protect(p, d, q, deadline=float("inf"))
    assert result["joint"][0]["status"] == "conflict"
    assert result["joint"][1]["status"] == "feasible"
    assert result["cohorts"]["all"]["n"] == 0


def test_incomplete_search_does_not_charge_an_error():
    p, d, q = toy()
    result = ext.protect(p, d, q, deadline=0)["cohorts"]["all"]
    assert result["original"]["unknown"] == 1
    assert result["original"]["loss_floor"] == 0


def test_exact_coefficients_and_alias_matching():
    # A float dot of these numbers can lose small differences.
    x = np.array([[1.0, 2.0**-70], [1.0, 0.0], [1.0, -0.0]])
    d = cap.Differences(x, np.array([0]), np.array([1]), signs=())
    assert ext.verified(d, [0], np.ones(2))
    assert not ext.verified(d, [0], -np.ones(2))
    assert ext.collisions(x, np.array([1, 1, 0], bool)) == 1
    assert ext.collisions(x, np.array([1, 0, 0], bool)) == 0
