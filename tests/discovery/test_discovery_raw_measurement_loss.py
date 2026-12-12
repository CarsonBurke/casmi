from dataclasses import replace

import numpy as np
import pytest

from casmi.data import corpus
from scripts.discovery import panel_spectra as batch
from scripts.discovery import raw_measurement_support as support
from scripts.discovery import raw_measurement_views as raw


def sample():
    x = np.r_[2.0, 1.0, 7.0, 1.0, 1.0, 2.0, np.arange(1.0, 515.0), 522.1, 523.0, 0.0, 8.0, 9.0]
    y = np.r_[1.0, 0.5, 0.5, 0.7, 0.6, 0.8, np.ones(514), 2.0, 3.0, 1.0, 0.0, 1.0]
    spec = np.array([0, 2, 6, len(x) - 1, len(x)], np.int64)
    pmz = np.array([100.0, 5.0, 520.0, 30.0])
    off, mass, intensity = corpus.clean_peaks(spec, x, y, pmz)
    measured = batch.TrainingBatch(
        scan=np.arange(4, dtype=np.uint32),
        mol_id=np.array([1, 1, 2, 3], np.uint32),
        precursor_mz=pmz,
        adduct_id=np.zeros(4, np.int16),
        lib_id=np.full(4, -1, np.int8),
        domain_id=np.full(4, -1, np.int8),
        high_res=np.ones(4, bool),
        owner_offsets=np.array([0, 2, 3, 4]),
        ce=np.full((4, 6), np.nan, np.float32),
        peak_off=off,
        mz=mass,
        intensity=intensity,
        _vocab=("[M+H]+",),
    )
    return measured, (spec, x, y)


def test_exact_native_overlay_reports_separate_censoring_and_truncation():
    measured, source = sample()
    stats, loc, mass, power = raw.audit(measured, np.arange(4), source)
    assert stats[:, raw.POS].tolist() == [2, 4, 516, 1]
    assert stats[:, raw.EDIT].tolist() == [0, 1, 1, 0]
    assert stats[2, raw.TAIL] == 2 and stats[2, raw.TAIL_I] == 2
    assert stats[2, raw.HIGH] == 2 and stats[2, raw.HIGH_I] == 5
    assert stats[2, raw.FAR] == 1 and stats[2, raw.FAR_I] == 3
    assert stats[2, raw.LEAD] == 1 and stats[2, raw.IGNORED] == 2
    overlay = raw.Overlay(stats, loc, mass, power, {})
    extended = raw.gather(measured, overlay, np.array([0, 2]))
    assert extended.peak_off.tolist() == [0, 2, 6, 7]
    assert extended.mol_id.tolist() == [1, 1, 3]
    assert extended.mz.tolist() == [1, 2, 1, 1, 2, 7, 9]
    np.testing.assert_allclose(extended.intensity, [0.5, 1, 0.7, 0.6, 0.8, 0.5, 1])
    corrupted = replace(measured, intensity=measured.intensity + 0.01)
    with pytest.raises(ValueError, match="archived peaks"):
        raw.audit(corrupted, np.arange(4), source)


def test_matched_ion_intersection_distinguishes_sibling_scans_and_repeated_masses():
    old = np.zeros((2, 6, 16), np.float32)
    old[1, :4, 0] = [1, 2, 3, 1]
    old[1, :4, 5] = [1, 1, 1, 0]
    new = old[1:].copy()
    new[0, :4, 0] = [1, 2, 3, 1]
    new[0, :4, 5] = [1, 2, 1, 1]
    controls = (np.array([0, 1, 3]), np.array([1, 2, 3]), np.array([1.0, 0.6, 0.8]))
    current = (np.array([0, 2]), np.array([1, 2]), np.array([0.6, 0.8]))
    out = support.overlap(old, new, controls, current, np.array([1]))
    np.testing.assert_allclose(out[0], [4, 4, 2, 2, 2, 1, 0.48, 0])
    assert support.summarize(out)["token_loss_above_quarter"] == 1
