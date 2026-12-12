"""No labels or physical caches needed for sparse menu adapters."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_physical_extend as ext


def _menus(sid):
    x = np.asarray(sid, dtype=np.int32)
    return SimpleNamespace(
        sid=x, groups=x + 1, positions=x + np.arange(len(sid))[:, None] * 10, native=x.astype(np.float32) / 2
    )


def test_requested_is_owner_specific():
    old = _menus([[1, 2, 3], [4, 1, -1], [-1, -1, -1], [4, 2, -1]])
    new = _menus([[2, 3, 1], [3, 4, 1], [2, -1, -1], [-1, -1, -1]])
    prior = ext.alignment(old, new)
    np.testing.assert_array_equal(prior, [[1, 2, 0], [-1, 0, 1], [-1, -1, -1], [-1, -1, -1]])
    np.testing.assert_array_equal(
        ext.requested(new, prior), [[2, -1, -1], [3, 4, -1], [2, -1, -1], [-1, -1, -1]]
    )
    new.groups[0, 1] += 1
    with pytest.raises(ValueError, match="address mismatch"):
        ext.alignment(old, new)


def _drawings(sid):
    sid = np.asarray(sid, dtype=np.int32)
    off = np.r_[0, np.cumsum(sid + 1)]
    ids = np.repeat(sid, sid + 1)
    cuts = 10 * ids + np.arange(len(ids)) - np.repeat(off[:-1], sid + 1)
    return SimpleNamespace(
        sid=sid,
        sites=np.broadcast_to(sid[:, None, None] + 1, (len(sid), 48, 8)).astype(np.uint8),
        whole=np.broadcast_to(sid[:, None] + 1, (len(sid), 24)).astype(np.uint8),
        cut_off=off,
        cuts=np.repeat(cuts[:, None], 24, axis=1).astype(np.uint8),
        mask=np.repeat((cuts + 64)[:, None], 2, axis=1).astype(np.uint64),
    )


def test_inventory_noncontiguous_ragged():
    sources = [_drawings([-1, 1, 3, 6]), _drawings([-1, 2, 3, 5, 7])]
    expected = _drawings([-1, 2, 3, 5, 6])
    got = ext.inventory(expected.sid, sources)
    for k, v in vars(expected).items():
        np.testing.assert_array_equal(getattr(got, k), v)
    with pytest.raises(ValueError, match="uncovered"):
        ext.inventory(np.asarray([-1, 4]), sources)
