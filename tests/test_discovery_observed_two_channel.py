"""The same heavy precursor may split across two disconnected bridge losses."""

from dataclasses import replace

import numpy as np
import pytest

from casmi import chem
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_raw as raw
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as k1
from scripts.discovery import observed_two_channel as conditioned


def _inputs(shifted=0, sodium=False):
    # C3H8 with two terminal bridges and a separate C3H6 triangle.
    index = np.array([[1, 0], [0, 2], [0, 0]], np.int32)
    whole = np.zeros((3, 24), np.uint8)
    whole[1, 5:10] = 3, 128, 0, 3, 8
    whole[2, 5:10] = 3, 128, 0, 3, 6
    cuts = np.zeros((2, 24), np.uint8)
    cuts[:, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    cuts[1, (0, 2)] = 2
    mask = np.array([[2, 0], [4, 0]], np.uint64)
    ring = np.zeros((3, 24), np.uint8)
    for i in range(3):
        ring[i, :10] = i, (i + 1) % 3, i, (i + 1) % 3, 1, i, 128, 0, i, 2 * i
    values = np.zeros((len(index), 96, 16), np.float32)
    ion = chem.parse_adduct("[M+Na]+" if sodium else "[M+H]+")
    for q, parent in enumerate(({"C": 3, "H": 8}, {"C": 3, "H": 6})):
        pmz = ion.ion_mz(chem.formula_mass(parent)) + shifted * isotope.DM_C13
        for count in (1, 2):
            for side in range(3):
                p = (count - 1) * 3 + side
                mz = ion.ion_mz(chem.formula_mass({"C": count, "H": 2 * count})) + side * isotope.DM_C13
                values[q, p, :8] = mz, pmz - mz, pmz, 0.1, 0.5, 0, 6, 1
    source = bridge.Inputs(
        np.array([-1, 100, 101], np.int32),
        np.zeros((3, 48, 8), np.uint8),
        values,
        whole,
        np.array([0, 0, 2, 2], np.int32),
        cuts,
        mask,
        index,
        np.zeros(index.size + 1, np.int32),
        np.zeros((0, 8), np.uint8),
        menu="test",
        sha256="test",
    )
    inv = k2.Inventory(
        np.array([0, 0, 0, 3], np.int32),
        ring,
        np.zeros(3, np.uint8),
        np.array([[0, 0], [1, 0], [0, 6]], np.int32),
    )
    return k1.condition(source), inv


@pytest.mark.slow(reason="First Numba compilation for multi-boundary isotope merge")
def test_parent_two_carbons_split_and_ordered_pairs():
    virtual, inv = _inputs(2)
    assert np.all(virtual.heavy[:2, :6] == 2)
    x = conditioned.assign(virtual, inv)
    assert len(x.hits) and x.menu == "test" and x.bridge == "test"
    assert np.all(np.diff(x.off)[virtual.index.ravel() == 0] == 0)
    for s in np.flatnonzero(virtual.index.ravel()):
        sl = slice(x.off[s], x.off[s + 1])
        events, label = x.hits[sl], x.isotope[sl]
        key = [conditioned._pair(h) for h in events]
        assert key == sorted(key)
        exact = (events[:, 1] & 15) == 6
        assert exact.any()
        np.testing.assert_array_equal(label[exact], events[exact, 0] % 3)
        mode = events[exact, 1] >> 5
        if virtual.index.ravel()[s] == 1:
            assert np.all(mode == 1)
        else:
            assert set(mode) == {2, 3}
        n = 1 + (events[exact, 0] >= 3)
        assert np.all(label[exact] <= n)
        assert np.all(2 - label[exact] <= 3 - n)
        assert np.max(np.abs(events[exact, 4:].copy().view("<i2"))) < 3


def test_reassigned_sodium_and_direct_no_isotope_equal():
    virtual, inv = _inputs(sodium=True)
    assert np.all(virtual.values[:2, :6, 6] == 9)
    assert np.all(virtual.source.values[:2, :6, 6] == 6)
    x = conditioned.assign(virtual, inv)
    direct = raw.assign(virtual, inv)
    assert np.array_equal(x.off, direct.off)
    assert np.array_equal(x.hits, direct.hits)
    assert not x.isotope.any() and np.any(x.hits[:, 1] & 16)


def test_zero_profile_and_subset_projection():
    v, inv = _inputs(1)
    empty = np.zeros_like(v.index)
    off, hits, iso = conditioned._events(v, inv, empty)
    assert not off.any() and not len(hits) and not len(iso)
    subset = v.index.copy()
    subset[0] = 0
    full = conditioned.assign(v, inv)
    off, hits, iso = conditioned._events(v, inv, subset)
    assert off[v.index.shape[1]] == 0
    assert np.array_equal(hits, full.hits[full.off[v.index.shape[1]] :])
    assert np.array_equal(iso, full.isotope[full.off[v.index.shape[1]] :])
    with pytest.raises(ValueError, match="crossed"):
        conditioned._events(v, inv, np.flip(v.index, 1))
    with pytest.raises(ValueError, match="wrong isotope"):
        conditioned.assign(replace(v, heavy=np.zeros_like(v.heavy)), inv)
