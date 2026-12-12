"""Mechanism checks for signed scan-context and density interventions."""

import numpy as np
import pytest

from scripts.discovery import scan_marks_grade as audit


def test_omitted_direct_support_requires_another_scan_and_preserves_padding():
    live = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]], bool)
    omitted = np.array([1, 1, 0, 1], bool)
    scans = np.array([2, 2, 1, 2])
    direct = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]], bool)
    recovered = direct.copy()
    recovered[3, 1] = True
    masks = audit.strata(live, scans, omitted, direct, recovered)
    assert np.flatnonzero(masks["omitted_high"]).tolist() == [0]
    assert np.flatnonzero(masks["omitted_low"]).tolist() == [1]
    assert np.flatnonzero(masks["no_recurrence"]).tolist() == [2]
    assert np.flatnonzero(masks["omitted_without_direct"]).tolist() == [3]
    scans[0] = 1
    with pytest.raises(ValueError, match="impossible"):
        audit.strata(live, scans, omitted, direct, recovered)


def test_matched_assigns_both_arms_equal_scan_count_weights():
    scans = np.array([1, 2, 2, 2, 3, 3, 3, 3, 4])
    high = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1], bool)
    values = np.array([1, 1, 0, 0, 0.5, 1, 1, 0.5, 0])
    result = audit.matched(scans, high, ~high, values)
    assert result == dict(strata=2, effective_pairs=3, high=2 / 3, low=0.5)
    with pytest.raises(ValueError, match="overlapping"):
        audit.matched(scans, high, high, values)


def test_scale_is_nonnegative_owner_specific_and_ignored_for_padding():
    base = np.array([[1, 2, -np.inf], [3, 4, 5]])
    correction = np.array([[0, 2, 10], [4, 5, 6]])
    e = audit.centered(base + correction, base)
    np.testing.assert_array_equal(e, [[-1, 1, 0], [-1, 0, 1]])
    assert audit.scale_fraction(e, e * np.array([[2], [0.5]])) == 1
    assert audit.scale_fraction(e, -e) == 0.75
    assert audit.scale_fraction(e, e) is None
    with pytest.raises(ValueError, match="offsets"):
        audit.centered(np.zeros_like(base), base)


def test_switches_separate_flips_ties_and_same_direction():
    truth = np.array([0, 1, 0, 2])
    live = np.array([0, 1, 1, 1])
    old = 1 - live
    x = np.array([[1, 0], [0, 1], [1, 1], [1, 0]])
    y = np.array([[0, 1], [0, 2], [1, 0], [0, 1]])
    assert audit.switches(truth, live, old, x, y) == [[2, 1, 0], [1, 0, 1]]
