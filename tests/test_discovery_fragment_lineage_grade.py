"""Grouped K1/K2 addresses and exact ancestry edge comparisons."""

import numpy as np
import pytest

from scripts.discovery import fragment_lineage_grade as audit


def test_local_addresses_do_not_sort_like_global_slots():
    h = np.array([0, 2, 3, 3, 4], np.int32)
    k = np.array([0, 2, 3, 3, 5], np.int32)
    z = np.zeros((4, 8), np.uint8)
    y = np.zeros((5, 8), np.uint8)
    z[:, 0] = [11, 3, 7, 8]
    y[:, 0] = [9, 2, 6, 4, 5]
    slots = np.array([0, 1, 2, 3])
    # Group 0 interleaves K1 and K2 addresses. Group 1 has no
    # links in slot 2 and a repeated pair of K2 peak assignments.
    pairs = np.array([[0, 1], [3, 1], [2, 5], [2, 1], [2, 1]], np.uint16)
    off = np.array([0, 3, 5], np.int32)
    windows = audit.ranges(slots, 2, off, pairs, h, k)
    assert windows.tolist() == [[0, 2], [2, 3], [3, 3], [3, 5]]
    offsets, words = audit.measured(slots, 2, windows, pairs, h, z, k, y)
    assert offsets.tolist() == [0, 2, 3, 3, 5]
    assert (words // audit.CELLS).tolist() == [0, 2, 1, 3, 3]
    assert (words % audit.CELLS // 96).tolist() == [11, 9, 7, 5, 5]
    assert (words % 96).tolist() == [3, 3, 6, 4, 4]
    pairs[0, 1] = 2
    with pytest.raises(ValueError, match="link slot"):
        audit.measured(slots, 2, windows, pairs, h, z, k, y)


def test_duplicate_edges_are_separate_from_different_binary_edges():
    words = np.array([1, 1, 1, 1, 1, 1 + audit.CELLS], np.int32)
    off = np.array([0, 2, 4, 5, 6, 6, 6])
    groups = audit.compare_edges(off, words, np.array([0, 0, 0, 0, 4]), np.arange(1, 6))
    assert groups["equal"].tolist() == [True, False, False, False, False]
    assert groups["counts"].tolist() == [False, True, False, False, False]
    assert groups["distinct"].tolist() == [False, False, True, True, False]
    assert groups["one_sided"].tolist() == [False, False, False, True, False]
    assert groups["none"].tolist() == [False, False, False, False, True]
