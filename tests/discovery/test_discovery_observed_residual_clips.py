import numpy as np
import pytest

from scripts.discovery import observed_residual_clips as c


def test_repeated_paths_and_multiple_carriers_share_an_owner_peak():
    idx = np.array([[1, 2], [3, 0], [1, 0]], np.int32)
    channel = np.zeros((3, 96), np.uint8)
    channel[1, :] = 33
    channel[2, :] = 1
    owners = np.array([0, 0, 2], np.int32)
    a = [95, 0, 0, 0, 255, 127, 0, 0]
    b = [95, 0, 0, 0, 0, 0, 0, 128]
    both = [1, 0, 0, 0, 0, 128, 255, 127]
    k1 = np.array([a, b, b, [0] * 8], np.uint8)
    k2 = np.array([a, both], np.uint8)
    off = np.array([0, 1, 2, 3, 3, 4, 4], np.int32)
    off2 = np.array([0, 1, 1, 2, 2, 2, 2], np.int32)
    args = idx, channel, owners, 3, off, k1, off2, k2
    r = c.describe(*c.census(*args))
    assert r["unresolved"] == [0, 2, 1, 0] and r["resolved"] == [1, 0, 1, 1]
    assert r["event_slots"] == dict(supported=4, hit=3, multiple=2, resolved=1)
    assert r["peak_slots"] == dict(supported=4, hit=3, multiple=1, resolved=1)
    assert r["peak_owners"] == dict(supported=2, hit=1, multiple=1, resolved=1)
    assert r["owner_peaks"] == [3, 2, 1, 2]
    assert r["slot_peaks"] == [5, 4, 2, 2]
    idx[0, 0] = 0
    with pytest.raises(ValueError, match="axis"):
        c.census(*args)


def test_roles():
    with pytest.raises(ValueError, match="role"):
        c.audit("test")
