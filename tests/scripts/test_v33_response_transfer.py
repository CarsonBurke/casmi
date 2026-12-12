"""Synthetic checks for the single-scan competition projection and external judge."""

import numpy as np
import pytest

from scripts.v33 import response_transfer as judge
from scripts.v33 import response_transfer_auc as auc
from scripts.v33 import response_transfer_closure as closure
from scripts.v33 import response_transfer_forward as physics
from scripts.v33 import response_transfer_inputs as inputs


def test_nominate_uses_exact_score_slots_without_formula_crossing():
    start = np.array([0, 5])
    score = np.array([2, 3, 9, 8, 6, 1, 7, 6], float)
    formula = np.array(list("ABBABCCC"))
    generated = np.array([0, 1, 0, 1, 0, 0, 1, 1], bool)
    keys = np.array(list("ABCDEFGH"))
    pairs, masks = inputs.nominate(start, formula, generated, score, keys)
    actual = {name: set(map(tuple, pairs[flag])) for name, flag in masks.items()}
    assert actual["cross"] == {(0, 2, 1), (0, 3, 0), (1, 6, 5)}
    assert actual["within"] == {(0, 2, 4), (1, 6, 7)}
    assert actual["leaders"] == {(0, 2, 3), (1, 6, 5)}
    assert actual["top2"] == {(0, 2, 3), (1, 6, 7)}
    assert actual["top5"] == {(0, 2, 0)}
    assert len(pairs) == len(set.union(*actual.values()))


def test_leader_touching_25_can_challenge_deeper_rival():
    n = 28
    score = -np.arange(n)
    formula = np.array(["A"] * 24 + ["B", "C", "C", "B"])
    generated = np.arange(n) >= 26
    pairs, masks = inputs.nominate(np.array([0]), formula, generated, score, np.arange(n))
    assert pairs[masks["cross"]].tolist() == [[0, 24, 27]]


def test_single_scan_schedule_groups_repeated_owners_without_joining_queries():
    index = np.array([4, 1, 5, 2, 1, 4, 1])
    valid = np.array([1, 1, 0, 1, 0, 1, 1], bool)
    off, ids = inputs.schedule(np.array([1, 4, 1, 2]), index, valid)
    np.testing.assert_array_equal(ids, [1, 6, 0, 5, 1, 6, 3])
    np.testing.assert_array_equal(off, [0, 2, 4, 6, 7])
    with pytest.raises(ValueError, match="empty challenge"):
        inputs.schedule(np.array([5]), index, valid)


def test_blinded_vote_orientation_and_equal_scan_weight_with_empty_ties():
    off, duel = np.array([0, 2, 3, 3, 3]), np.array([0, 2, 4])
    sign = np.array([-1, 1])
    raw = np.array([4, 6, -1], np.float32)
    actual = judge.aggregate(raw, off, duel, sign)
    np.testing.assert_array_equal(actual, [-2, 0])
    np.testing.assert_array_equal(judge.aggregate(-raw, off, duel, -sign), actual)
    margins = np.array([5, -1, 0, 0], np.float32)
    np.testing.assert_array_equal(judge.aggregate(margins, off, duel, sign), actual)
    margins[2] = 1
    with pytest.raises(ValueError, match="nonzero margin"):
        judge.aggregate(margins, off, duel, sign)
    np.testing.assert_array_equal(judge.aggregate(margins, off, duel, sign, global_scan=True), [-2, 0.5])
    with pytest.raises(ValueError, match="row count"):
        judge.aggregate(raw[:-1], off, duel, sign)
    with pytest.raises(ValueError, match="bad transfer"):
        judge.aggregate(np.array([np.nan]), off, duel, sign)


def test_forward_family_closure_observes_endpoints_and_optional_formula():
    families = np.array([11, 11, 20, 30, 40])
    pairs = np.column_stack([np.arange(5)] * 3)
    owners = dict(copy=np.arange(5) == 0, formula=np.arange(5) == 2)
    endpoints = dict(alias=np.arange(5) == 3, formula=np.arange(5) == 4)
    actual = physics.holdout(families, pairs, owners, endpoints)
    np.testing.assert_array_equal(actual, [0, 0, 1, 0, 1])
    assert not physics.holdout(families, pairs, owners, endpoints, formula=True).any()
    assert closure.heavy("C3H6NO2") == closure.heavy("C3H7NO2")
    assert closure.heavy("C3H6NO2") != closure.heavy("C3H6O2")


def test_locked_tape_rejects_wrong_digest_and_reserved_control_name(tmp_path):
    path = tmp_path / "tape.npz"
    np.savez(path, catalogue=np.ones(3))
    with pytest.raises(ValueError):
        judge.read_predictions(path, "0" * 64)
    with pytest.raises(ValueError, match="reserved"):
        judge.read_predictions(path, judge._sha(path))
    np.savez(path, full=np.ones(3))
    assert judge.read_predictions(path, judge._sha(path))["full"].tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="matching Forward exclusions"):
        judge.run(path, judge.SIGNED)


def test_auc_compares_only_separate_families_in_same_cell_with_half_ties():
    scores = {"full": np.array([1, 1, 1, 3]), "forward": np.array([4, 3, 2, 1])}
    families = np.array([0, 1, 0, 2])
    correct = np.array([True, True, False, False])
    cell = np.array([0, 0, 0, 1])
    multiplicity = np.array([[1, 1, 1], [1, 0, 2], [2, 1, 0]], float)
    result = auc.compare(scores, correct, ~correct, families, cell, multiplicity)
    assert result["comparisons"] == 1 and result["valid_draws"] == 2
    assert result["auc"] == {"full": 0.5, "forward": 1.0}
    assert result["ci95"] == [-0.5, -0.5]


def test_quartiles_hold_equal_gaps_together_and_follow_permutations():
    channels = np.array([0, 1] * 5)
    gap = np.array([3, 10, 3, 12, 1, 15, 2, 10, 4, 10])
    bins = auc.quartile(channels, gap)
    assert bins[0] == bins[2] and bins[1] == bins[7] == bins[9]
    order = np.argsort(gap, kind="stable")
    np.testing.assert_array_equal(auc.quartile(channels[order], gap[order]), bins[order])
