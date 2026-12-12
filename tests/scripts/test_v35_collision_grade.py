"""Small adversarial fixtures for the frozen collision judge."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.metric import grouped_rr
from scripts.v35 import collision_grade as cg


def test_no_inferred_rivals_or_duplicates():
    owners = np.array([0, 0, 0, 1])
    formula = np.zeros(4)
    labels = cg.cliques(owners, formula, np.array([1, 0, 0]), np.array([2, 1, 2]))
    np.testing.assert_array_equal(labels, [0, 0, 0, 3])
    for a, b in (([0, 0], [1, 2]), ([0, 1], [1, 2]), ([0, 0, 1], [1, 1, 2]), ([1], [0]), ([1], [3])):
        with pytest.raises(ValueError):
            cg.cliques(owners, formula, np.array(a), np.array(b))
    with pytest.raises(ValueError, match="cross-formula"):
        cg.cliques(owners, np.arange(4), np.array([0]), np.array([1]))


def test_archive_checks_order_before_restricting_to_shared_keys():
    head = [f"k{i}" for i in range(25)]
    table = cg.order([None, *head, head[0], "tail", ""], head)
    assert table["tail"] == 26 and table[head[0]] == 1
    assert cg.order([], []) == {}
    with pytest.raises(ValueError, match="top 25"):
        cg.order([*head, "tail"], head[::-1])


def test_missing_keys_are_neither_worst_scored_nor_removed():
    key = np.array(["a", "b", "c", "d", "e", "f"])
    owner = np.zeros(len(key), int)
    label = np.array([0, 1, 0, 0, 4, 4])
    direct = np.arange(len(key), 0, -1)
    donor = np.array([-5, -1, np.nan, -3, np.nan, -2])
    use = cg.competitors(label, np.isfinite(donor))
    np.testing.assert_array_equal(use, [True, False, False, True, False, False])
    slots = cg.slate_judge.Slots.build(direct, owner, key, use, label)
    np.testing.assert_array_equal(slots.apply(donor), [3, 5, 4, 6, 2, 1])
    np.testing.assert_array_equal(slots.apply(np.zeros(len(key))), direct)
    with pytest.raises(ValueError, match="missing"):
        slots.apply(np.full(len(key), np.nan))


def test_truth_edges_use_both_orientations_and_equal_owner_weight():
    c = SimpleNamespace(
        owner=np.array([0, 0, 0, 1, 1]),
        family=np.array([2, 2]),
        truth=np.array([False, True, False, False, True]),
    )
    i, j = np.array([0, 0, 1, 3]), np.array([1, 2, 2, 4])
    v = dict(
        direct=np.array([2, 2, 3, 1, 2]),
        v13=np.array([-3, -1, -2, -1, -2]),
        conditional=np.array([3, 2, 1, 2, 1]),
    )
    d = cg.direction(c, i, j, np.ones(5, bool), v)
    assert (d["judged_pairs"], d["judged_owners"], d["families"]) == (3, 2, 1)
    assert d["direct"] == dict(wins=1, ties=1, losses=1, owner_mean=0.625)
    assert d["v13"]["owner_mean"] == d["conditional"]["owner_mean"] * 2 == 0.5
    assert d["direct_only"]["conditional"] == 0 and d["v13_only"]["conditional"] == 1
    missing = cg.direction(c, i, j, ~c.truth, v)
    assert missing["judged_pairs"] == 0 and missing["direct"]["owner_mean"] is None


def test_bound_can_cross_cutoff_but_cannot_pass_unrelated_keys_or_break_ties():
    n = 27
    score = np.arange(n, 0, -1, dtype=float)
    owner = np.zeros(n, int)
    labels = np.arange(n)
    labels[-1] = 24
    truth = np.arange(n) == n - 1
    use = cg.competitors(labels, np.ones(n, bool))
    for tied in (False, True):
        if tied:
            score[25] = score[24]
        slots = cg.slate_judge.Slots.build(score, owner, np.arange(n), use, labels)
        measured = grouped_rr(np.array([0]), truth, slots.apply(truth.astype(float)))
        assert measured[0] == pytest.approx(0.02 if tied else 0.04)


def test_native_coverage_gap_counts_unchanged_owner_denominator():
    c = SimpleNamespace(
        start=np.array([0, 2, 4, 6]),
        owner=np.repeat(np.arange(4), 2),
        truth=np.array([1, 0, 1, 0, 0, 0, 1, 0], bool),
        weight=np.full(4, 0.25),
        outcomes=dict(direct=np.array([1, 1, 0, 0.5])),
    )
    y = cg.coverage(
        c,
        c.owner,
        np.array([1, 0, 0, 1, 1, 1, 1, 1], bool),
        np.array([0.5, 0, 1, 1]),
        np.array([1, 0, 1, 1], bool),
        np.full(4, 4),
        np.ones(4, bool),
    )
    assert y["collision_truths"] == 3
    assert y["movable_shared_slots"] == 4
    assert y["exclusive_collision_truths"] == 1
    gap = y["native_gap"]
    for key in ("both_no_shared_rival", "both_shared_collision", "only_direct", "only_v13"):
        assert gap[key]["n"] == 1
    assert sum(x["mixed_contribution"] for x in gap.values()) == 0
