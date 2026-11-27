from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from scripts.tta_cal.calibration import C13, CE_GRID, IDENTITY_KNOBS, _isotope_jitter, build_patch, collect


@dataclass
class PhysicalStore:
    spectra: list
    precursor_mz: np.ndarray
    ce: np.ndarray
    path: Path | None = None

    def peaks(self, scan):
        return self.spectra[scan]


def make_store(specs, labels, path=None):
    precursors, peaks = zip(*specs, strict=True)
    ce = np.full((len(peaks), 6), np.nan, dtype=np.float32)
    for i, label in enumerate(labels):
        if label is not None:
            ce[i, :len(label)] = label
    return PhysicalStore(peaks, np.array(precursors), ce, path)


def spectrum(low_mass, precursor_intensity=None):
    masses = low_mass + 10. * np.arange(8)
    intensity = np.arange(40., 120., 10.)
    if precursor_intensity is not None:
        masses = np.r_[masses, 400.]
        intensity = np.r_[intensity, precursor_intensity]
    return 400., (masses, intensity)


def test_energy_cues_censor_missing_precursor_and_preserve_known_metadata():
    raw = make_store([spectrum(280., 1500.), spectrum(90., 5.), spectrum(90.),
                      spectrum(200.), (400., (np.array([20., 40.]), np.ones(2)))],
                     [None, None, None, [25., 40.], None])
    patch = build_patch(raw, [4, 3, 1, 0, 2, 2])
    assert np.array_equal(patch.scan, np.arange(5))
    assert CE_GRID[0] < patch.ce[0, 0] < patch.ce[2, 0] < patch.ce[1, 0] < CE_GRID[-1]
    assert np.isnan(collect(raw, [2]).survival[0])
    assert np.array_equal(patch.ce[3], raw.ce[3], equal_nan=True)
    assert np.array_equal(patch.constant_ce[3], raw.ce[3], equal_nan=True)
    assert np.array_equal(np.isfinite(patch.ce), np.isfinite(patch.constant_ce))
    assert np.isnan(patch.ce[4]).all() and patch.report["abstained_missing_ce"] == 1
    assert patch.report["precursor_detected"] == 2
    assert np.all(patch.knobs == IDENTITY_KNOBS)


def test_acquisition_metadata_reference_beats_fixed_prior_without_target_labels(tmp_path):
    varied = [spectrum(float(v), 300.) for v in np.linspace(50., 280., 40)]
    labels = [[float(v)] for v in np.linspace(50., 20., 40)]
    reference = make_store(varied, labels, tmp_path / "reference")
    target = make_store(varied + [spectrum(80.)], labels + [None], tmp_path / "target")
    anchors = collect(reference, np.arange(40))
    patch = build_patch(target, np.arange(41), reference=anchors)
    audit = patch.report["known_ce_masked"]
    assert patch.report["reference_energy_anchors"] == 40
    assert audit["scans"] == 40
    assert audit["inferred_mae"] < audit["constant_mae"]
    assert np.array_equal(patch.ce[:-1], target.ce[:-1], equal_nan=True)
    assert patch.knobs.shape == (41, 5) and np.all(patch.knobs[:, 0] == 0)
    source = patch.subset([40, 0])
    source.save(tmp_path / "perturbation.npz")
    with np.load(tmp_path / "perturbation.npz", allow_pickle=False) as read:
        assert set(read.files) == {"scan", "ce", "constant_ce", "knobs"}
        assert np.array_equal(read["scan"], [0, 40])
        assert np.array_equal(read["ce"], patch.ce[[0, 40]], equal_nan=True)
    with pytest.raises(ValueError, match="shares physical"):
        build_patch(reference, [11], reference=anchors)
    with pytest.raises(ValueError, match="outside"):
        source.subset([1])


def test_isotope_jitter_is_differential_and_isolated():
    mz = np.array([70., 70. + C13 + .0004, 160., 340., 340. + C13 - .0012, 500.])
    w = np.array([50., 10., 20., 80., 25., 60.])
    abs_jitter, ppm = _isotope_jitter(mz, w)
    assert abs_jitter == pytest.approx(.0004)
    assert ppm == pytest.approx(.0012 * 1.e6 / 340.)
    shifted = _isotope_jitter(mz + .2, w)
    assert shifted[0] == pytest.approx(abs_jitter)
    assert shifted[1] == pytest.approx(.0012 * 1.e6 / 340.2)
