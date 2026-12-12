"""Unit tests for pure-physics MS/MS spectrum denoising (`casmi.specuni.denoise`)."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.chem import ELECTRON, formula_mass, parse_formula
from casmi.e2s.kpack import PackedSpectra
from casmi.specuni.denoise import (
    DenoiseConfig,
    above_pmz_valid_mask,
    denoise_packed_spectra,
    denoise_scan,
    mass_defect_valid_mask,
    ringing_valid_mask,
)


def _ion_mz(formula: str, charge: int = 1) -> float:
    return (formula_mass(parse_formula(formula)) - charge * ELECTRON) / abs(charge)


def test_filter_c_drops_known_ft_noise_peaks() -> None:
    ft_noise = np.array([80.3223, 58.7475, 180.7478, 321.5543, 68.643, 200.624, 68.2621, 137.5102])
    keep = mass_defect_valid_mask(ft_noise, charge=1)
    assert not keep.any(), f"Expected all FT noise peaks dropped, kept: {ft_noise[keep]}"


def test_filter_c_keeps_real_organic_halogenated_sodiated_fragments() -> None:
    real_ions = [
        ("C6H13", 1),
        ("C6H4Br", 1),
        ("C6H4I", 1),
        ("C5H11O4P", 1),
        ("C15H24O2Na", 1),
        ("C15H24O2K", 1),
        ("C12H22O11Na", 1),
        ("Br", -1),
        ("I", -1),
        ("H2PO4", -1),
        ("HSO4", -1),
        ("C6Br5", 1),
        ("C6H5Cl2", 1),
        ("C2H6N", 1),
        ("NH4", 1),
        ("C30H61", 1),
    ]
    mzs = np.array([_ion_mz(f, z) for f, z in real_ions], dtype=np.float64)
    keep = mass_defect_valid_mask(mzs, charge=1)
    dropped = [(real_ions[i], float(mzs[i])) for i in np.flatnonzero(~keep)]
    assert keep.all(), f"Filter C falsely dropped real ions: {dropped}"


def test_filter_c_exempts_multiply_charged_ions() -> None:
    mzs = np.array([80.3223, 180.5012, 321.5543])
    assert mass_defect_valid_mask(mzs, charge=2).all()
    assert mass_defect_valid_mask(mzs, charge=-2).all()


def test_filter_a_drops_ringing_sidelobes_keeps_precursor_and_m_minus_h() -> None:
    pmz = 350.2000
    mzs = np.array([
        pmz - 1.0078,
        pmz - 0.60,
        pmz - 0.25,
        pmz - 0.10,
        pmz - 0.01,
        pmz + 0.01,
        pmz + 0.25,
        pmz + 0.50,
        pmz + 1.00335,
    ])
    keep = ringing_valid_mask(mzs, pmz)
    expected = np.array([True, True, False, False, True, True, False, False, True])
    np.testing.assert_array_equal(keep, expected)


def test_filter_b_drops_above_precursor_only() -> None:
    pmz = 350.2000
    mzs = np.array([100.05, pmz - 1.0078, pmz, pmz + 0.01, pmz + 0.40, pmz + 0.50, pmz + 1.00335])
    keep = above_pmz_valid_mask(mzs, pmz)
    expected = np.array([True, True, True, True, True, False, False])
    np.testing.assert_array_equal(keep, expected)


def test_denoise_scan_renormalizes_and_enforces_safety_guard() -> None:
    cfg = DenoiseConfig.from_mode("ABC")
    pmz = 300.1500
    mzs = np.array([80.3223, 150.0910, pmz - 0.25, pmz], dtype=np.float64)
    w = np.array([0.4, 0.2, 0.3, 0.1], dtype=np.float32)
    mz_out, w_out, idx = denoise_scan(mzs, w, pmz, cfg, charge=1)
    np.testing.assert_array_equal(idx, np.array([1, 3]))
    np.testing.assert_allclose(mz_out, np.array([150.0910, pmz]))
    np.testing.assert_allclose(w_out, np.array([2.0 / 3.0, 1.0 / 3.0], dtype=np.float32), atol=1e-6)
    assert np.isclose(w_out.sum(), 1.0, atol=1e-6)

    mzs_fb = np.array([80.3223, 58.7475, pmz - 0.25, pmz], dtype=np.float64)
    w_fb = np.array([0.4, 0.2, 0.3, 0.1], dtype=np.float32)
    mz_out2, w_out2, idx2 = denoise_scan(mzs_fb, w_fb, pmz, cfg, charge=1)
    np.testing.assert_array_equal(idx2, np.arange(4))
    np.testing.assert_allclose(mz_out2, mzs_fb)
    assert np.isclose(w_out2.sum(), 1.0, atol=1e-6)


def test_denoise_packed_spectra_preserves_orig_local_idx_and_renorm() -> None:
    sp = PackedSpectra(
        mz=np.array([80.3223, 120.0810, 299.90, 300.15, 91.0542, 105.0699, 200.10], dtype=np.float64),
        w=np.array([0.4, 0.2, 0.3, 0.1, 0.5, 0.3, 0.2], dtype=np.float32),
        off=np.array([0, 4, 7], dtype=np.int64),
        feat=None,
        adduct_id=np.array([0, 0], dtype=np.int64),
        lib_id=np.array([0, 0], dtype=np.int64),
        domain_id=np.array([0, 0], dtype=np.int64),
        ce=np.array([[20.0], [20.0]], dtype=np.float32),
        precursor_mz=np.array([300.15, 200.10], dtype=np.float64),
        charge=np.array([1, 1], dtype=np.int64),
        carrier_mass=np.array([np.nan, np.nan], dtype=np.float64),
        carrier_h=np.array([0, 0], dtype=np.int64),
        kept=np.array([True, True], dtype=bool),
    )
    sp_dn, orig_idx, stats = denoise_packed_spectra(sp, DenoiseConfig.from_mode("ABC"))
    assert orig_idx is not None
    assert stats["peaks_in"] == 7 and stats["peaks_out"] == 5
    np.testing.assert_array_equal(sp_dn.off, np.array([0, 2, 5]))
    np.testing.assert_array_equal(orig_idx[0:2], np.array([1, 3]))
    np.testing.assert_array_equal(orig_idx[2:5], np.array([0, 1, 2]))
    assert np.isclose(sp_dn.w[0:2].sum(), 1.0, atol=1e-6)
    assert np.isclose(sp_dn.w[2:5].sum(), 1.0, atol=1e-6)
