"""Exact seven-channel transition support and carrier matching."""

import numpy as np
import pytest

from scripts.discovery import conditional_cleavage_grade as audit


def test_repeated_carrier_counts_distinct_scans_not_peaks():
    ions = np.zeros((3, 3, 16))
    ions[:, :2, 2] = 225
    ions[:, 1, 5] = [0, 1, 8]
    ions[1, 1, 6] = 15
    assert audit.carrier(ions).tolist() == [False, False, True]
    ions[0, 1, 6] = 25
    with pytest.raises(ValueError, match="metadata"):
        audit.carrier(ions)


def test_orientation_is_unordered_and_empty_cuts_count():
    marks = np.zeros((5, 2, 32), np.uint8)
    marks[0, 0, 3] = 7
    marks[1, 1, 3] = 7
    marks[1, :, 28:] = 10
    marks[2, 0, 3] = 6
    marks[4, :, 7] = 3
    owner = np.array([0, 1, 2, 2, 3, 4, 4, 5])
    ids = np.array([0, 1, 0, 3, 2, 3, 3, 4])
    left = np.array([0, 0, 0, 0, 0, 4])
    right = np.arange(1, 7)
    stats = audit.classify(marks, ids, owner, 7, left, right)
    assert stats["same"].tolist() == [True, False, False, False, False, False]
    assert stats["unequal"].tolist() == [False, False, True, True, True, False]
    assert stats["one_sided"].tolist() == [False, False, False, True, False, False]
    assert stats["blank"].tolist() == [False, False, False, False, False, True]
    assert stats["asymmetric"].tolist() == [True, True, True, False, False, False]
