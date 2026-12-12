"""Preserve independent owner observations across repeated physical and policy keys."""

import numpy as np
import pytest

from scripts.discovery import observed_bridge as bridge


def test_same_sid_separate_observations_reused_within_owner():
    raw = np.array(
        [[[42, 10, -1], [10, -1, -1], [-1, -1, -1]], [[10, 42, 35], [42, 10, -1], [-1, -1, -1]]], np.int32
    )
    sid, index, merged, gather = bridge.axes(raw)
    assert sid.tolist() == [-1, 10, 35, 42]
    np.testing.assert_array_equal(sid[index], raw)
    assert np.count_nonzero(merged) == 5
    assert gather[0, 0, 0] == gather[1, 0, 1]
    assert gather[0, 0, 0] != gather[1, 1, 0]
    assert np.all(merged.ravel()[gather[0, 2]] == 0)
    # Give every owner/graph pair a distinct observable count.
    length = np.where(merged.ravel() > 0, np.arange(merged.size), 0)
    offset = np.r_[0, np.cumsum(length)].astype(np.int32)
    payload = np.repeat(np.arange(merged.size), length).astype(np.uint8)
    hits = np.broadcast_to(payload[:, None], (len(payload), 8)).copy()
    off, found = bridge._reindex(gather[0].ravel(), offset, hits)
    np.testing.assert_array_equal(np.diff(off), length[gather[0].ravel()])
    assert np.array_equal(found[:, 0], np.repeat(gather[0].ravel(), np.diff(off)))


def test_empty_menus_and_invalid_id():
    raw = np.full((3, 2, 4), -1, np.int64)
    sid, index, merged, gather = bridge.axes(raw)
    assert sid.tolist() == [-1] and not index.any() and not merged.any()
    assert not merged.ravel()[gather].any()
    raw[1, 0, 2] = -2
    with pytest.raises(ValueError, match="addresses"):
        bridge.axes(raw)


def test_portable_mass_convention_matches_raw_ions():
    np.testing.assert_array_equal(bridge.carriers(), bridge.match.carriers())
