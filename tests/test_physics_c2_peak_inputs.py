"""Physical scans bind otherwise identical released and all-peak c2 inputs."""

import numpy as np
import pytest

from casmi.aligned.pack import top_peaks
from casmi.aligned.wdata import copy_peaks
from casmi.data.corpus import clean_peaks
from scripts.physics.c2_peak_inputs import PeakInputStore, raw_tail, released_indices


@pytest.mark.parametrize("n,quota", [(99, 118), (99, 59), (117, 13), (10, 13), (8, 118)])
def test_released_indices_follow_both_actual_c2_peak_cuts(n, quota):
    mz = np.arange(n, dtype=np.float64) + 35.05
    # Ties in original and sqrt intensities exercise deployed lower-m/z priority.
    intensity = np.resize(np.array([.9, .5, .5, .1, 1, .2], dtype=np.float32), n)
    intensity[-2:] = [np.float32(.50000006), np.float32(.5)]
    off = np.array([0, n], dtype=np.int64)
    active = min(n, 64)
    acquired_mz = np.empty(active, dtype=np.float64)
    weights = np.empty(active, dtype=np.float32)
    packed_off = np.array([0, active], dtype=np.int64)
    top_peaks(mz, intensity, off, np.array([0]), 64, acquired_mz, weights, packed_off)
    cap = min(n, 64, quota)
    adduct, ce, precursor = np.array([1]), np.array([[20.]]), np.array([189.])
    legacy_mz = np.zeros((1, cap), dtype=np.float32)
    legacy_w = np.zeros_like(legacy_mz)
    copy_peaks(0, np.array([0]), quota, packed_off, acquired_mz.astype(np.float32), weights,
               adduct, ce, precursor, np.empty((1, 1), int), np.empty((1, 1, 1)),
               np.empty((1, 1)), np.empty((1, cap), int), legacy_mz, legacy_w)
    indices = released_indices(intensity, quota)
    np.testing.assert_array_equal(mz[indices].astype(np.float32), legacy_mz[0])
    np.testing.assert_array_equal(np.sqrt(intensity[indices] / intensity.max()), legacy_w[0])


def test_restored_tail_recovers_only_clean_extras_and_rejects_unbound_store(tmp_path):
    mz = np.r_[np.arange(515, dtype=np.float64) / 5 + 0.1, np.nan, 600.]
    weight = np.r_[np.arange(1, 516, dtype=np.float64), 500., 200.]
    _, stored_mz, stored_w = clean_peaks(np.array([0, len(mz)]), mz, weight, np.array([150.]))
    missing_mz, missing_w = raw_tail(mz, weight, 150., stored_mz, stored_w)
    np.testing.assert_array_equal(missing_mz, mz[:3])
    np.testing.assert_array_equal(missing_w, (weight[:3] / 515).astype(np.float32))
    with pytest.raises(ValueError, match="differs"):
        raw_tail(mz, weight, 150., stored_mz, 0.9 * stored_w)
    for name, array in (("mz", stored_mz), ("intensity", stored_w), ("peak_off", [0, 512])):
        np.save(tmp_path / f"{name}.npy", array)
    path = tmp_path / "restored.npz"
    np.savez(path, rows=[0], offsets=[0, 3], mz=missing_mz, intensity=missing_w)
    store = PeakInputStore(tmp_path, restored=path)
    packed = store.pack([[0], [], [0, 0]])
    assert packed.bag_offsets.tolist() == [0, 515, 515, 1545]
    np.testing.assert_array_equal(packed.mz[:515], mz[:515].astype(np.float32))
    assert np.count_nonzero(packed.scan_slot == 1) == 515
    assert store.pack([[0]], released=True).bag_offsets.tolist() == [0, 64]
