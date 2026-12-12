"""Independent rank ties, exact exclusions and varied support sizes."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import crossfit_mass_audit as audit
from scripts.discovery import crossfit_mass_bank as producer


def test_first_eligible_rows_are_canonical_with_ties_and_empty_composition():
    prices = np.array([4, 5, 5, 4, 4, 4, 3, 5, 5], np.float32)
    starts = np.array([0, 4, 7])
    scan = np.array([0, 4, 7, 9])
    allowed = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0], bool)
    x = np.array([[2, 0], [6, -1], [-1, -1]], np.int32)

    def check():
        return audit.boundary(prices, scan, starts, allowed, x)

    assert check() == -1
    for first in ([2, 3], [0, 2], [1, 2], [2, 2], [2, -1], [2, 6]):
        x[0] = first
        assert check() == 0
    x[0] = [2, 0]
    x[2, 0] = 7
    assert check() == 2


def test_recover_all_windows_and_detect_changed_mapping():
    g = np.array([0, 1, 2, 2, 3, 4, 5])
    off = np.r_[0, np.cumsum([1, 6, 33, 34, 75, 911])]
    formula = np.zeros((6, 16), np.int16)
    formula[:, 0] = [6, 4, 1, 5, 2, 3]
    base = off[:-1] * 2 + 17
    targets = off[g].copy()
    targets[3] = -1
    native = SimpleNamespace(
        owners=np.arange(len(g), dtype=np.uint32), group=g, off=off, rep_start=base, formula=formula
    )
    sid = np.where(np.arange(64) < np.diff(off)[g, None], np.arange(64) + base[g, None], -1)
    result, counts = producer.build(native, targets, sid)
    _, stats = audit.verify(native, targets, result)
    assert counts == dict(stats, fallback=0)
    histogram = audit.overlaps(result)
    assert all(sum(v.values()) == 24 * 3 for v in histogram.values())
    result.turn[0, 0] = 42
    with pytest.raises(ValueError, match="phase"):
        audit.verify(native, targets, result)
    result.turn[0, 0] = 0
    result.maps[1, 0] = result.maps[1, 1]
    with pytest.raises(ValueError, match="physical"):
        audit.verify(native, targets, result)
