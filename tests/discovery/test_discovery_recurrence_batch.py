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


def test_physical_schedule_and_terminal_dummy():
    from scripts.discovery.recurrence_batch import budget
    from scripts.discovery.recurrence_batch_check import expand

    inputs = fixture()
    source.segments.py_func(*inputs)
    owner, off, _, _, _, span, _ = inputs
    ids = np.array([[[0, 1], [1, 0], [1, 1]]], np.int32)
    sizes = budget(np.zeros((2, 2)), ids, owner, off, span, physical=True)
    np.testing.assert_array_equal(sizes.volumes[0], [[8, 4, 5], [8, 4, 5], [4, 2, 2]])
    expanded = expand(ids[0], owner, 3)
    np.testing.assert_array_equal(expanded, [[0, 1, 2], [2, 0, 1], [2, 2, 3]])
    virtual = budget(np.zeros((3, 2)), ids, owner, off, span, physical=False)
    np.testing.assert_array_equal(virtual.volumes[0], [[6, 3, 4], [6, 3, 4], [2, 2, 2]])


def test_reference_marks_orientations_and_aliases():
    from scripts.discovery.recurrence_batch_check import reference
    from scripts.discovery.recurrence_routes_release import Inputs

    owner, off, events, axis, support, _, _ = fixture()
    events[:5, 2:5] = [
        [1, 1, 4],
        [134, 1, 0],
        [166, 1, 0],
        [198, 4, 1],
        [230, 4, 1],
    ]
    events[5:, 2:5] = [0, 0, 4]
    events[:, 7] = 2
    events[:, 8:10] = 128
    events[:, 10] = 1
    x = Inputs(
        role="fit",
        sha256="",
        origin={},
        owner=owner,
        off=off,
        events=events,
        axis=axis,
        context=np.zeros((3, 16), np.float16),
        support=support,
        starts=np.arange(0, 7, 2, dtype=np.int32),
        member_scan=np.arange(6, dtype=np.int32),
        occurrence=np.arange(6, dtype=np.int32),
        mark=np.zeros((6, 2), np.float32),
        scans=np.array([0, 4, 6], np.int32),
        scan=np.zeros((6, 16), np.float32),
    )
    positions = np.arange(513)
    cut = np.minimum((positions + 127) // 128, 3).astype(np.int32) * 2
    ring = cut // 2 * 5
    out = reference(x, np.array([0, 3, 2, 1]), cut, ring, 10)
    np.testing.assert_array_equal(
        out["link"], [[3, 0], [2, 1], [3, 1], [28, 23], [29, 22], [4, 0], [4, 0], [8, 0]]
    )
    np.testing.assert_array_equal(out["family"], [0, 1, 0, 0, 1, 2, 2, 3])
    np.testing.assert_array_equal(out["family_candidate"], [0, 0, 256, 384])
    np.testing.assert_array_equal(out["bucket"], [0, 1, 2, 0, 1, 3, 3, 4])
    np.testing.assert_array_equal(out["features"][:, 28], [2] * 8)
    np.testing.assert_array_equal(out["features"][:, 31], [1, 2, 1, 1, 2, 1, 1, 2])
