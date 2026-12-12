"""Ragged projection, sign control and judge fixtures on synthetic comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.v34 import domain_transfer as judge
from scripts.v34 import domain_transfer_issue as issue


def inputs():
    return dict(
        names=["timstof", "orbitrap", "qtof"],
        ids=np.array([1, 0, 2, 1]),
        domain=[0, 2, 1],
        original=np.zeros(3, dtype=np.int64),
        pmz=np.array([255.0, 255.0, 315.0]),
        measured=np.array([255.0, 255.0, 315.0]),
        ce=np.array([[10.0, 20.0], [np.nan, np.nan], [25.0, np.nan]]),
        energies=[[10, 20], None, [25]],
    )


def test_instrument_preserves_repeated_observation_ids():
    np.testing.assert_array_equal(issue.instrument(**inputs()), [2, 0, 1, 2])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("domain", [0, 1, 2]),
        ("original", np.array([0, 1, 0])),
        ("names", ["timstof", "foo", "qtof"]),
        ("measured", [255.0, 315.0, 255.0]),
        ("energies", [None, [10.0, 20.0], [25.0]]),
        ("ids", np.array([-1])),
        ("ids", np.array([3])),
    ],
)
def test_reject_wrong_acquisition_or_instrument(field, value):
    with pytest.raises(ValueError):
        issue.instrument(**{**inputs(), field: value})


def fixture():
    off = np.array([0, 0, 1, 3, 4, 4])
    domains = np.array([2, 0, 1, 0, 1])
    old = {"global": np.zeros((5, 2, 4), np.float32), "obs": np.zeros((4, 2, 16), np.float32)}
    new = {k: v.copy() for k, v in old.items()}
    new["global"][0, 0, 0] = 1.0
    new["obs"][2, 0, 1] = 1.0
    return off, domains, old, new


def test_empty_segments_and_noncontiguous_votes():
    changed, peaks, off = issue.subset(*fixture())
    np.testing.assert_array_equal(changed, [1, 0, 1, 0, 1])
    np.testing.assert_array_equal(peaks, [0, 1, 1, 0])
    np.testing.assert_array_equal(off, [0, 0, 2, 2])


@pytest.mark.parametrize(
    ("key", "row", "col", "value"), [("global", 1, 1, -0.0), ("obs", 0, 2, 0.1), ("obs", 1, 0, 1.0)]
)
def test_unmodified_instrument_or_support_must_be_exact(key, row, col, value):
    args = fixture()
    args[-1][key][row, 0, col] = value
    with pytest.raises(ValueError):
        issue.subset(*args)


def test_margin_patch_preserves_ties_and_rejects_tiny_sign_changes():
    x = np.array([0.0, 1.0, -1e-14])
    changed = np.array([True, False, True])
    newer = np.array([-1.0, 0.0])
    actual = issue.corrected(x, x[changed], changed, newer, exact=True)
    np.testing.assert_array_equal(actual, [-1.0, 1.0, 0.0])
    np.testing.assert_array_equal(x, [0.0, 1.0, -1e-14])
    with pytest.raises(ValueError, match="control sign"):
        issue.corrected(x, -x[changed], changed, newer, exact=False)
    with pytest.raises(ValueError, match="control sign"):
        issue.corrected(x, np.array([1e-16, -1e-14]), changed, newer, exact=False)


def test_disjoint_instrument_duels():
    groups = judge.classify(np.array([1, 2, 2, 0, 0, 1]), np.array([0, 2, 3, 5, 6]))
    assert [np.flatnonzero(groups[k]).item() for k in ("mixed", "orbitrap", "timstof", "qtof")] == [
        0,
        1,
        2,
        3,
    ]
    with pytest.raises(ValueError, match="partially changed"):
        judge.classify(np.array([0, 1]), np.array([0, 2]))


def test_incumbent_favored_on_ties_and_no_truth_counts_only_once():
    truth = np.array([1, 0, 0, 1, 1, 0, 0, 1, 0, 0], bool)
    pairs = np.array([[0, 0, 1], [1, 2, 3], [2, 4, 5], [3, 6, 7], [2, 8, 9]])
    old = np.array([-1.0, -1.0, 0.0, 0.0, -1.0])
    new = np.array([0.0, 0.0, -1.0, -1.0, 1.0])
    movement = np.array([0.02, -0.01, -0.03, 0.01])
    summary = judge.changes(truth, pairs, old, new, movement)
    assert summary == pytest.approx(
        dict(
            changed=5,
            saved_defense=1,
            new_recovery=1,
            lost_recovery=1,
            new_harm=1,
            no_truth=1,
            gained=0.03,
            lost=0.04,
            net=-0.01,
        )
    )
    with pytest.raises(ValueError, match="RR attribution"):
        judge.changes(truth, pairs, old, new, -movement)


def test_direct_scores_follow_both_graph_orders_and_ignore_per_scan_offsets():
    from scripts.v34.domain_transfer_edges import parity

    boundaries = np.array([0, 2, 5])
    slots = np.array([[1, 0], [2, 4], [4, 3], [0, 1]])
    raw = np.array([5.0, 9.0, 11.0, 13.0, 14.0])
    edges = np.array([0.2, 0.4, 0.1, 0.0])
    signed = {"raw": np.array([4.0, -3.0, 1.0, -4.0]), "conditional": np.array([-0.2, 0.1, 0.0, 0.2])}
    result = parity(boundaries, slots, raw, edges, signed)
    assert result["raw"]["max_abs"] == 0
    assert result["conditional"]["signs"] == 0
    with pytest.raises(ValueError, match="direct control mismatch"):
        parity(boundaries, slots, raw, -edges, signed)
