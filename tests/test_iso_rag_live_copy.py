from pathlib import Path

import numpy as np
import pytest

from casmi.isoformer.library_copy import quarantine_donors


class Spectra:
    def __init__(self, path, rows):
        self.path = Path(path)
        self.peak_off = np.r_[0, np.cumsum([len(mz) for mz, _ in rows])].astype(np.int64)
        self.mz = np.concatenate([np.asarray(mz, dtype=np.float64) for mz, _ in rows])
        self.intensity = np.concatenate([np.asarray(w, dtype=np.float32) for _, w in rows])

    def __len__(self):
        return len(self.peak_off) - 1


def test_copy_closure_includes_other_hidden_scans_and_indirect_donors():
    base = np.arange(40, 48, dtype=np.float64)
    short = np.array([82.0, 108.0, 139.0])
    omitted_hidden = np.arange(60, 68, dtype=np.float64)
    q = Spectra("hidden", [(base, [1] * 8), (omitted_hidden, [1] * 8), (short, [1, 2, 3])])
    r = Spectra("library", [
        (base + 5.0, [1] * 8),
        (np.r_[base + .0007, 175.0], [0] * 8 + [1]),
        (np.r_[base + .0014, 175.0007], [1] * 9),
        (short + .0004, [3, 6, 9]),
        (short + .0004, [9, 1, 1]),
        (omitted_hidden, [1] * 8),
        (np.r_[short, 140], [1] * 4),
    ])
    np.testing.assert_array_equal(quarantine_donors(q, r, [2, 0], range(len(r))), [1, 2, 3])
    np.testing.assert_array_equal(quarantine_donors(q, r, [0, 2], [0, 2, 3, 4]), [3])


def test_equal_length_processed_copy_can_match_only_in_other_direction():
    q = Spectra("hidden", [(np.arange(40, 48), [1] * 8)])
    r = Spectra("library", [(np.r_[np.arange(40, 47), 46.0005], [1] * 8)])
    np.testing.assert_array_equal(quarantine_donors(q, r, [0], [0]), [0])


def test_same_physical_row_and_boundaries_are_explicit():
    q = Spectra("hidden", [([], []), ([80.0], [1]), ([100.0], [1])])
    np.testing.assert_array_equal(quarantine_donors(q, q, [0, 2], [0, 1, 2]), [0, 2])
    np.testing.assert_array_equal(quarantine_donors(q, q, [], [0]), np.array([], np.int64))
    with pytest.raises(ValueError, match="physical rows"):
        quarantine_donors(q, q, [3], [0])
    with pytest.raises(ValueError, match="physical rows"):
        quarantine_donors(q, q, [0], [-1])


def test_malformed_peaks_fail_closed():
    q = Spectra("hidden", [([70, 60], [1, 1])])
    r = Spectra("library", [([60, 70], [1, 1])])
    with pytest.raises(ValueError, match="sorted finite masses"):
        quarantine_donors(q, r, [0], [0])
