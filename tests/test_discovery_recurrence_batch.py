"""Directed route addresses and paired reductions."""

import numpy as np
import pytest

from scripts.discovery import recurrence_batch_segments as source


def fixture():
    n = 3 * 128
    owner = np.array([0, 0, 1], np.int32)
    off = np.zeros(n + 1, np.int32)
    off[[1, 129, 257]] = [5, 1, 2]
    off = off.cumsum(dtype=np.int32)
    events = np.zeros((off[-1], 12), np.uint8)
    events[:, 0] = [1, 0, 1, 1, 0, 0, 0, 0]
    events[:, 5] = [0, 1, 2, 0, 1, 1, 0, 0]
    axis = np.array([0, 2, 3], np.int32)
    support = np.array([[0, 2, 0], [1, 0, 1], [1, 0, 0]], np.uint8)
    span = np.empty((n + 1, 2), np.int32)
    local = np.empty(off[-1], np.int32)
    return owner, off, events, axis, support, span, local


def test_segments():
    vals = fixture()
    source.segments.py_func(*vals)
    span, local = vals[-2:]
    np.testing.assert_array_equal(
        span[[0, 1, 128, 129, 256, 257, 384]], [[0, 0], [2, 3], [2, 3], [3, 4], [3, 4], [4, 5], [4, 5]]
    )
    np.testing.assert_array_equal(local >> 16, [0, 1, 2, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(local & 65535, [0, 1, 0, 0, 1, 0, 0, 0])


def test_changed_segments():
    vals = fixture()
    vals[4][0, 1] = 1
    with pytest.raises(ValueError, match="distinct support"):
        source.segments.py_func(*vals)
    vals[2][0, 5] = 3
    with pytest.raises(ValueError, match="invalid support"):
        source.segments.py_func(*vals)
