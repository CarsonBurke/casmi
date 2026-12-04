"""Unit tests for Track D zero-training per-scan sub-ppm mass-error coherence primitives."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.chem import ELEMENT_INDEX, formula_mass, parse_formula  # noqa: E402
from scripts.physics.audit_ppm_coherence import (  # noqa: E402
    _exact_prec_mz,
    _nearest_ppm,
    _theoretical_ions,
    _weighted_mad,
    _weighted_median,
)


def test_weighted_median_and_mad_shift_invariance() -> None:
    vals = np.array([3.8, 4.0, 4.1, 4.2, 12.0], dtype=np.float64)
    ws = np.array([1.0, 3.0, 3.0, 2.0, 0.2], dtype=np.float64)
    med = _weighted_median(vals, ws)
    assert 3.95 <= med <= 4.15
    mad_cal = _weighted_mad(vals, ws, med)
    mad_raw = _weighted_mad(vals, ws, 0.0)
    mad_flip = _weighted_mad(vals, ws, -med)
    assert mad_cal < 0.25
    assert mad_cal < mad_raw < mad_flip


def test_nearest_ppm_and_sign_convention() -> None:
    ions = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    # Simulate a +4.0 ppm systematic positive drift on all peaks
    obs = ions * (1.0 + 4.0e-6)
    near_m, ppm = _nearest_ppm(ions, obs)
    assert np.allclose(near_m, ions)
    assert np.allclose(ppm, 4.0, atol=1e-3)


def test_theoretical_ions_includes_carrier_and_neutral_loss_routes() -> None:
    f = parse_formula("C6H12O6")
    cnts = np.zeros((1, len(ELEMENT_INDEX)), dtype=np.int16)
    for el, c in f.items():
        cnts[0, ELEMENT_INDEX[el]] = c
    masses = np.array([formula_mass(f)], dtype=np.float64)
    # Formate adduct must include both [M+CH2O2-H]- and [M-H]- carrier routes
    ions_form = _theoretical_ions(cnts, masses, "[M+CH2O2-H]-")
    mz_form = _exact_prec_mz("C6H12O6", "[M+CH2O2-H]-")
    mz_mh = _exact_prec_mz("C6H12O6", "[M-H]-")
    assert math.isfinite(mz_form) and math.isfinite(mz_mh)
    assert np.min(np.abs(ions_form - mz_form)) < 1e-6
    assert np.min(np.abs(ions_form - mz_mh)) < 1e-6

    # NH4+ adduct must include both [M+NH4]+ and [M+H]+ routes
    ions_nh4 = _theoretical_ions(cnts, masses, "[M+NH4]+")
    mz_nh4 = _exact_prec_mz("C6H12O6", "[M+NH4]+")
    mz_h = _exact_prec_mz("C6H12O6", "[M+H]+")
    assert np.min(np.abs(ions_nh4 - mz_nh4)) < 1e-6
    assert np.min(np.abs(ions_nh4 - mz_h)) < 1e-6
