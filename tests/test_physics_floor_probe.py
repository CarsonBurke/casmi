from types import SimpleNamespace

import numpy as np

from casmi.forward.data import ITEMS, N_CARRIER, N_LOSS
from scripts.physics.floor_probe import FlooredSpectra
from scripts.physics.slot_peak_contacts import ion_family_coverage, rank_weights


def test_floored_spectra_use_each_native_base_peak_and_keep_exact_boundary():
    original = SimpleNamespace(
        peak_off=np.array([0, 4, 4, 8]),
        mz=np.array([10., 20., 30., 40., 11., 21., 31., 41.]),
        intensity=np.array([1., .01, .009, .8, .25, .0025, .0024, .01], np.float32),
        precursor_mz=np.array([95., 96., 97.]),
    )
    floored = FlooredSpectra(original)
    np.testing.assert_array_equal(floored.peak_off, [0, 3, 3, 6])
    np.testing.assert_array_equal(floored.peaks(0)[0], [10., 20., 40.])
    np.testing.assert_array_equal(floored.peaks(1)[0], [])
    np.testing.assert_array_equal(floored.peaks(2)[0], [11., 21., 41.])
    assert floored.precursor_mz is original.precursor_mz
    assert len(original.intensity) == 8
    assert not floored.intensity.flags.writeable


def test_full_peak_weights_preserve_order_and_ties_without_zeroing_the_tail():
    intensity = np.array([10., 1., 10., 100., 1000.])
    weight = rank_weights(intensity)
    np.testing.assert_array_equal(weight, rank_weights(np.log1p(intensity)))
    np.testing.assert_allclose(weight.sum(), 1, rtol=2e-7)
    assert weight[0] == weight[2]
    assert 0 < weight[1] < weight[0] < weight[3] < weight[4]


def test_direct_coverage_tracks_each_family_once_and_keeps_unmatched_peaks():
    mass = np.array([100., 150.])
    items = np.zeros((2, ITEMS))
    valid = np.zeros_like(items, dtype=bool)
    intact = 3 * N_CARRIER * N_LOSS
    transfer = intact + N_CARRIER * N_LOSS
    loss = intact + N_CARRIER
    items[0, [intact, transfer, loss]] = [101., 101., 105.]
    valid[0, [intact, transfer, loss]] = True
    peaks = np.array([101., 105., 160.])
    rank = np.array([.2, .3, .5], np.float32)
    out = ion_family_coverage(mass, items, valid, peaks, 104., rank)
    np.testing.assert_allclose(out[0], [1 / 3, 1 / 3, 1 / 3, 0])
    np.testing.assert_allclose(out[1], [.2, .2, .2, 0])
