"""Verify the tournament projection, deletion certificates and scan mapping."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import expit

from scripts.v34 import choice_stability as choice
from scripts.v34 import choice_stability_issue as issue


def test_probability_order_solves_complete_bradley_terry_and_handles_saturation():
    d = choice.unpack(4, np.array([0.3, -0.7, 1.8, 1.1, 0.4, 0.2]))
    fitted = root(lambda u: (expit(u[:, None] - u) - expit(d)).sum(1) + u.mean(), np.zeros(4))
    assert fitted.success
    np.testing.assert_array_equal(np.argsort(choice.rank(d)[0]["bt"]), np.argsort(fitted.x))
    u = np.array([-1000.0, 0, 1000.0])
    values, _ = choice.rank(u[:, None] - u)
    assert all(np.isfinite(v).all() and np.all(np.diff(v) > 0) for v in values.values())
    for n in (1, 4):
        scores, prefix = choice.rank(np.zeros((n, n)))
        assert np.all(prefix == n) and all(np.all(v == 0) for v in scores.values())


def test_inferior_rival_can_reverse_both_ordinary_orders_but_not_strict():
    d = choice.unpack(3, np.array([0.1, 0.2, 10.0]))
    scores, prefix = choice.rank(d)
    np.testing.assert_array_equal(prefix, [1, 2, 3])
    np.testing.assert_array_equal(scores["strict_bt"], [2, 1, 0])
    report = choice.diagnose(d, scores, prefix, np.array([1, 1, 2]))
    for name in ("bt", "ls"):
        assert scores[name][0] < scores[name][1]
        assert report[name + "_tail_single"] == report["same_" + name + "_tail_flip"] == 1
    assert report["strict_bt_leader_defeated"] == 0


def test_cycle_permutation_and_every_subset_of_dominated_options():
    d = choice.unpack(6, np.array([1, -2, 1, 2, 3, 3, 4, 5, 1, 9, 2, 1, -4, 0, -1]))
    permutation = [3, 1, 2, 5, 0, 4]
    scores, prefix = choice.rank(d)
    permuted, _ = choice.rank(d[np.ix_(permutation, permutation)])
    for name in scores:
        np.testing.assert_array_equal(permuted[name], scores[name][permutation])
    np.testing.assert_array_equal(prefix[:3], [3, 3, 3])
    for size in range(4):
        for keep in combinations([3, 4, 5], size):
            take = [0, 1, 2, *keep]
            local, _ = choice.rank(d[np.ix_(take, take)])
            np.testing.assert_array_equal(local["strict_bt"][:3] + 3 - size, scores["strict_bt"][:3])


def test_cuts_are_complete_for_every_four_candidate_tournament_including_ties():
    edges = np.array(list(product((-1, 0, 1), repeat=6)))
    matrices = np.zeros((len(edges), 4, 4))
    matrices[:, *np.triu_indices(4, 1)] = edges
    matrices -= matrices.transpose(0, 2, 1).copy()
    expected = np.full((len(edges), 4), 4)
    for size in (3, 2, 1):
        for prefix in combinations(range(4), size):
            tail = np.delete(np.arange(4), prefix)
            wins = (matrices[:, prefix][:, :, tail] > 0).all(axis=(1, 2))
            expected[np.ix_(wins, prefix)] = size
    actual = [choice.strict_order(d)[1] for d in matrices]
    np.testing.assert_array_equal(actual, expected)


def test_shortest_reversal_matches_exhaustive_search():
    rng = np.random.default_rng(3)
    for _ in range(20):
        delta = rng.normal(size=7)
        removable = rng.random(7) < 0.7
        witness = choice.reversal(delta, removable)
        options = np.flatnonzero(removable)
        feasible = [
            remove
            for n in range(1, len(options) + 1)
            for remove in combinations(options, n)
            if delta.sum() * np.delete(delta, remove).sum() < 0
        ]
        if feasible:
            assert tuple(sorted(witness)) in feasible and len(witness) == len(feasible[0])
        else:
            assert len(witness) == 0


def test_signed_slot_and_acquisition_order_with_interleaving_and_singleton():
    axes = dict(
        start=np.array([0, 3]),
        slot_off=np.array([0, 2, 4, 6, 7]),
        slot_instance=np.array([2, 6, 0, 4, 1, 5, 3]),
        scan_ids=np.array([0, 0, 0, 1, 2, 2, 2]),
        rows=np.array([1, 2, 4, 7, 1, 2, 4]),
        scan_owner=np.array([0, 1, 0]),
    )
    edges = np.array([1.0, 3, 2, 1, 5, 6])
    index = [2, 0, 1]
    mean = choice.unpack(3, np.array([1.0, 4, 4]))[np.ix_(index, index)]
    expected, _ = choice.rank(mean)
    control = np.r_[mean.mean(1), 0]
    formula = np.zeros(4)
    issued, counts, error = issue.project(edges, axes, formula, control)
    assert error == 0 and counts["edges"] == 3 and counts["slates"] == 2
    for key in issued:
        np.testing.assert_array_equal(issued[key], np.r_[expected[key], 0])
    with pytest.raises(ValueError, match="conditional control"):
        issue.project(-edges, axes, formula, control)
    with pytest.raises(ValueError, match="edge count"):
        issue.project(edges[:-1], axes, formula, control)
    axes["slot_instance"][1] = 5
    with pytest.raises(ValueError, match="grid"):
        issue.project(edges, axes, formula, control)
