"""inverse2's serve-time acquisition render: floor then count, energies from the same drawn acquisition."""

from __future__ import annotations

import numpy as np

from casmi.spectra import SpectrumStore
from scripts.inverse2 import render_rescore


def toy_store() -> SpectrumStore:
    s = SpectrumStore.__new__(SpectrumStore)
    s.mz = np.arange(10, dtype=np.float64) + 100
    s.intensity = np.array([1, 50, 100, 2, 80, 0.5, 100, 3, 4, 5], np.float32)
    s.peak_off = np.array([0, 5, 5, 10])
    s.ce = np.full((3, 3), np.nan, np.float32)
    s.mol_id = np.zeros(3)
    return s


def test_render_keeps_peaks_over_the_floor_then_the_strongest_and_takes_the_energies():
    acq = {"floor": np.array([0.04], np.float32), "count": np.array([2], np.int32),
           "ce": np.array([[35.0, np.nan, np.nan]], np.float32)}
    out, record = render_rescore.rendered_store(toy_store(), np.array([2, 0, 2]), acq)
    assert out.peaks(0)[0].tolist() == [102.0, 104.0]  # 1 and 2 are under 4% of 100; then the 2 strongest
    assert out.peaks(2)[0].tolist() == [106.0, 109.0]  # 100 and 5 (4 is exactly the floor, but the cap is 2)
    assert len(out.peaks(1)[0]) == 0  # not a query spectrum: empty
    assert out.ce[0, 0] == 35.0 and out.ce[2, 0] == 35.0 and np.isnan(out.ce[1, 0])
    assert record == {"spectra": 2, "peaks_cut": 2, "peaks_before": 10, "peaks_after": 4}
