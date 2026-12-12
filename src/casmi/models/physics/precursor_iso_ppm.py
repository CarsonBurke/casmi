"""Precursor isotope (M+1 13C, M+2 37Cl/81Br/34S/13C2) & Student-t ppm likelihoods.

Extracts raw MS2 peaks in ``[pmz - 0.5, pmz + 4.5]`` BEFORE SpecDenoise ABC
(``mz <= pmz + 0.45``) truncates the precursor isotope envelope, computes exact
Poisson-binomial theoretical M+1/M0 and M+2/M0 ratios from any candidate formula
(or ``ELEM11`` vector), and scores candidates with calibrated Student-t log-likelihoods
for both precursor isotope ratios and precursor mass accuracy (with systematic
instrument/batch ppm offset estimation).

Invariant: when ``M0`` is absent or below the noise floor, ``log_p_iso`` returns
strictly ``0.0`` (neutral, never penalizing candidates for unobservable isotopes).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from casmi.chem import MONOISOTOPIC, formula_mass, parse_adduct, parse_formula

# Canonical ELEM11 ordering shared across CASMI retrieval / writer / forward stacks.
ELEM11_NAMES: tuple[str, ...] = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "RDBE")
_ELEM10_NAMES: tuple[str, ...] = ELEM11_NAMES[:10]
_ELEM10_INDEX: dict[str, int] = {e: i for i, e in enumerate(_ELEM10_NAMES)}

# Exact IUPAC mass defects (Da) relative to monoisotopic peak M0.
DM_C13: float = 1.003354835   # 13C - 12C
DM_N15: float = 0.997034893   # 15N - 14N
DM_H2: float = 1.006276746    # 2H - 1H
DM_O17: float = 1.0042171     # 17O - 16O
DM_S33: float = 0.9993877     # 33S - 32S

DM_S34: float = 1.9957959     # 34S - 32S (+1.99580 Da)
DM_CL37: float = 1.9970499    # 37Cl - 35Cl (+1.99705 Da)
DM_BR81: float = 1.9979535    # 81Br - 79Br (+1.99795 Da)
DM_O18: float = 2.004245      # 18O - 16O
DM_C13_2: float = 2.00670967  # 2 * (13C - 12C) (+2.00671 Da)

# Exact natural isotope abundances (p0, p1, p2) per element (IUPAC standard).
# Ratio factors r1 = p1 / p0 and r2 = p2 / p0 enter the exact Poisson-binomial
# generating function G(x) / P(M0) = prod_e (1 + r1_e x + r2_e x^2)^{n_e}.
ISOTOPE_ABUNDANCES: dict[str, tuple[float, float, float]] = {
    "C":  (0.9893,   0.0107,   0.0),
    "H":  (0.999885, 0.000115, 0.0),
    "N":  (0.99636,  0.00364,  0.0),
    "O":  (0.99757,  0.00038,  0.00205),
    "P":  (1.0,      0.0,      0.0),
    "S":  (0.9499,   0.0075,   0.0425),
    "F":  (1.0,      0.0,      0.0),
    "Cl": (0.7576,   0.0,      0.2424),
    "Br": (0.5069,   0.0,      0.4931),
    "I":  (1.0,      0.0,      0.0),
    "Si": (0.92223,  0.04685,  0.03092),
    "B":  (0.801,    0.0,      0.0),  # 11B is dominant; 10B is M-1
}

_R1_ELEM10 = np.array(
    [ISOTOPE_ABUNDANCES[e][1] / ISOTOPE_ABUNDANCES[e][0] for e in _ELEM10_NAMES],
    dtype=np.float64,
)
_R2_ELEM10 = np.array(
    [ISOTOPE_ABUNDANCES[e][2] / ISOTOPE_ABUNDANCES[e][0] for e in _ELEM10_NAMES],
    dtype=np.float64,
)
# Mask separating mass-deficient M+2 heteroatoms (S, Cl, Br: +1.9958..+1.9980 Da)
# from the +2.004..+2.007 Da (18O / 13C2) region.
_M2_HETERO_MASK = np.array([e in ("S", "Cl", "Br") for e in _ELEM10_NAMES], dtype=np.float64)
_M2_O18_MASK = np.array([e == "O" for e in _ELEM10_NAMES], dtype=np.float64)
_R2_HETERO_ELEM10 = _R2_ELEM10 * _M2_HETERO_MASK
_R2_O18_ELEM10 = _R2_ELEM10 * _M2_O18_MASK


@dataclass(frozen=True)
class PrecursorIsotopeObs:
    """Observed precursor isotope ratios extracted from raw MS2 peaks."""

    m0_present: bool
    m0_mz: float = 0.0
    m0_intensity: float = 0.0
    m1_intensity: float = 0.0
    m2_hetero_intensity: float = 0.0
    m2_c2_intensity: float = 0.0
    m2_total_intensity: float = 0.0
    r1_obs: float = 0.0
    r2_hetero_obs: float = 0.0
    r2_c2_obs: float = 0.0
    r2_total_obs: float = 0.0
    m2_resolved: bool = True
    n_valid_scans: int = 0
    n_total_scans: int = 0
    charge: int = 1
    adduct: str | None = None


@dataclass(frozen=True)
class TheoreticalIsotopeRatios:
    """Exact Poisson-binomial theoretical M+1/M0 and M+2/M0 ratios."""

    r1_total: float
    r1_c13: float
    r2_hetero: float
    r2_c2: float
    r2_total: float


@dataclass(frozen=True)
class IsotopeLikelihoodConfig:
    """Calibrated Student-t likelihood parameters for MS2 precursor isotopes.

    On MS/MS instruments (e.g. timsTOF), quadrupole isolation partially attenuates
    M+1 (~0.80x) and M+2 (~0.75x) relative to MS1. Set ``m1_transmission=1.0,
    m2_transmission=1.0`` for unattenuated MS1 or synthetic spectra.
    """

    m1_transmission: float = 0.80
    m2_transmission: float = 0.75
    sigma_r1_abs: float = 0.03
    sigma_r1_rel: float = 0.30
    sigma_r2_abs: float = 0.02
    sigma_r2_rel: float = 0.35
    noise_floor: float = 0.003
    df: float = 4.0
    use_m2: bool = True
    m2_weight: float = 1.0


def extract_precursor_isotope_window(
    mzs: Sequence[float] | np.ndarray,
    intensities: Sequence[float] | np.ndarray,
    precursor_mz: float,
    *,
    low_offset: float = 0.5,
    high_offset: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw MS2 peaks in ``[pmz - 0.5, pmz + 4.5]`` BEFORE SpecDenoise truncation.

    Returns ``(win_mzs, win_intensities)`` as sorted float64 arrays containing only
    finite peaks with positive intensity.
    """
    mz_arr = np.asarray(mzs, dtype=np.float64)
    int_arr = np.asarray(intensities, dtype=np.float64)
    if mz_arr.size == 0 or int_arr.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    if mz_arr.shape != int_arr.shape:
        raise ValueError(f"mzs shape {mz_arr.shape} != intensities shape {int_arr.shape}")

    lo = float(precursor_mz) - float(low_offset)
    hi = float(precursor_mz) + float(high_offset)
    mask = (
        np.isfinite(mz_arr)
        & np.isfinite(int_arr)
        & (int_arr > 0.0)
        & (mz_arr >= lo)
        & (mz_arr <= hi)
    )
    if not np.any(mask):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    wmz = mz_arr[mask]
    wint = int_arr[mask]
    if wmz.size > 1 and np.any(np.diff(wmz) < 0.0):
        order = np.argsort(wmz, kind="mergesort")
        wmz = wmz[order]
        wint = wint[order]
    return wmz, wint


def measure_scan_precursor_isotopes(
    mzs: Sequence[float] | np.ndarray,
    intensities: Sequence[float] | np.ndarray,
    precursor_mz: float,
    *,
    tol_ppm: float = 15.0,
    min_tol_da: float = 0.003,
    m0_tol_ppm: float = 20.0,
    m0_min_intensity: float = 0.01,
    charge: int = 1,
    adduct: str | None = None,
) -> PrecursorIsotopeObs:
    """Measure observed M0, M+1 (13C), and M+2 (37Cl/81Br/34S/13C2) from one raw MS2 scan.

    Anchors M+1 and M+2 mass lookups to the observed ``M0`` peak m/z so systematic
    instrument mass drift cancels out. Returns ``m0_present=False`` whenever M0 is
    absent or below ``m0_min_intensity``.
    """
    z = max(1, abs(int(charge)))
    wmz, wint = extract_precursor_isotope_window(mzs, intensities, precursor_mz)
    if wmz.size == 0:
        return PrecursorIsotopeObs(m0_present=False, n_valid_scans=0, n_total_scans=1, charge=z, adduct=adduct)

    tol_m0 = max(float(min_tol_da), float(precursor_mz) * float(m0_tol_ppm) * 1e-6)
    m0_idx = np.where(np.abs(wmz - float(precursor_mz)) <= tol_m0)[0]
    if m0_idx.size == 0:
        return PrecursorIsotopeObs(m0_present=False, n_valid_scans=0, n_total_scans=1, charge=z, adduct=adduct)

    best_m0 = int(m0_idx[int(np.argmax(wint[m0_idx]))])
    i0 = float(wint[best_m0])
    m0_mz = float(wmz[best_m0])
    if not math.isfinite(i0) or i0 < float(m0_min_intensity):
        return PrecursorIsotopeObs(m0_present=False, n_valid_scans=0, n_total_scans=1, charge=z, adduct=adduct)

    tol_da = max(float(min_tol_da), m0_mz * float(tol_ppm) * 1e-6)

    # M+1 (13C, +1.003355 Da / z, ±tol_da)
    m1_mask = np.abs(wmz - (m0_mz + DM_C13 / z)) <= tol_da
    i1 = float(wint[m1_mask].sum()) if np.any(m1_mask) else 0.0

    # M+2 sub-channels: mass-deficient heteroatoms (34S/37Cl/81Br) vs 13C2
    m2_hetero_mask = (
        (np.abs(wmz - (m0_mz + DM_S34 / z)) <= tol_da)
        | (np.abs(wmz - (m0_mz + DM_CL37 / z)) <= tol_da)
        | (np.abs(wmz - (m0_mz + DM_BR81 / z)) <= tol_da)
    )
    m2_c2_mask = np.abs(wmz - (m0_mz + DM_C13_2 / z)) <= tol_da
    m2_total_mask = m2_hetero_mask | m2_c2_mask

    i2_hetero = float(wint[m2_hetero_mask].sum()) if np.any(m2_hetero_mask) else 0.0
    i2_c2 = float(wint[m2_c2_mask].sum()) if np.any(m2_c2_mask) else 0.0
    i2_total = float(wint[m2_total_mask].sum()) if np.any(m2_total_mask) else 0.0

    # Heteroatom M+2 and 13C2 are resolved when their separation cleanly exceeds tol_da
    m2_resolved = bool(((DM_C13_2 - DM_BR81) / z) > 1.5 * tol_da)

    return PrecursorIsotopeObs(
        m0_present=True,
        m0_mz=m0_mz,
        m0_intensity=i0,
        m1_intensity=i1,
        m2_hetero_intensity=i2_hetero,
        m2_c2_intensity=i2_c2,
        m2_total_intensity=i2_total,
        r1_obs=i1 / i0,
        r2_hetero_obs=i2_hetero / i0,
        r2_c2_obs=i2_c2 / i0,
        r2_total_obs=i2_total / i0,
        m2_resolved=m2_resolved,
        n_valid_scans=1,
        n_total_scans=1,
        charge=z,
        adduct=adduct,
    )


def measure_bag_precursor_isotopes(
    scans: Sequence[Mapping[str, Any] | tuple[Any, ...]],
    *,
    tol_ppm: float = 15.0,
    min_tol_da: float = 0.003,
    m0_tol_ppm: float = 20.0,
    m0_min_intensity: float = 0.01,
    adduct: str | None = None,
) -> PrecursorIsotopeObs:
    """Aggregate raw precursor isotope observations across a multi-scan query bag.

    Each element of ``scans`` may be either:
    - a mapping with keys ``ms2_mzs``/``mz``, ``ms2_normalized_intensities``/``intensity``,
      ``precursor_mz`` (and optional ``charge``, ``adduct``), or
    - a tuple ``(mzs, intensities, precursor_mz)`` (with optional 4th element ``charge``).

    Intensity-pools ``sum(I_{M+k}) / sum(I_{M0})`` over all scans where ``M0`` is
    observable above ``m0_min_intensity``. If no scan has observable ``M0``, returns
    ``PrecursorIsotopeObs(m0_present=False, ...)``.
    """
    n_total = len(scans)
    if n_total == 0:
        return PrecursorIsotopeObs(m0_present=False, n_valid_scans=0, n_total_scans=0, adduct=adduct)

    sum_i0 = 0.0
    sum_i1 = 0.0
    sum_i2_h = 0.0
    sum_i2_c = 0.0
    sum_i2_t = 0.0
    weighted_m0_mz = 0.0
    n_valid = 0
    resolved_votes = 0
    first_charge = 1
    first_adduct = adduct

    for sc in scans:
        if isinstance(sc, Mapping):
            mzs = sc.get("ms2_mzs") if "ms2_mzs" in sc else sc["mz"]
            ints = sc.get("ms2_normalized_intensities") if "ms2_normalized_intensities" in sc else sc["intensity"]
            pmz = float(sc["precursor_mz"])
            sc_adduct = sc.get("adduct", adduct)
            if "charge" in sc and sc["charge"] is not None:
                z = max(1, abs(int(sc["charge"])))
            elif sc_adduct:
                parsed = parse_adduct(str(sc_adduct))
                z = max(1, abs(parsed.charge)) if parsed is not None else 1
            else:
                z = 1
        else:
            mzs, ints, pmz = sc[0], sc[1], float(sc[2])
            z = max(1, abs(int(sc[3]))) if len(sc) > 3 and sc[3] is not None else 1
            sc_adduct = str(sc[4]) if len(sc) > 4 and sc[4] is not None else adduct

        obs = measure_scan_precursor_isotopes(
            mzs,
            ints,
            pmz,
            tol_ppm=tol_ppm,
            min_tol_da=min_tol_da,
            m0_tol_ppm=m0_tol_ppm,
            m0_min_intensity=m0_min_intensity,
            charge=z,
            adduct=sc_adduct,
        )
        if obs.m0_present:
            if n_valid == 0:
                first_charge = obs.charge
                if first_adduct is None:
                    first_adduct = obs.adduct
            n_valid += 1
            sum_i0 += obs.m0_intensity
            sum_i1 += obs.m1_intensity
            sum_i2_h += obs.m2_hetero_intensity
            sum_i2_c += obs.m2_c2_intensity
            sum_i2_t += obs.m2_total_intensity
            weighted_m0_mz += obs.m0_mz * obs.m0_intensity
            if obs.m2_resolved:
                resolved_votes += 1

    if n_valid == 0 or sum_i0 <= 0.0:
        return PrecursorIsotopeObs(
            m0_present=False,
            n_valid_scans=0,
            n_total_scans=n_total,
            adduct=first_adduct,
        )

    return PrecursorIsotopeObs(
        m0_present=True,
        m0_mz=weighted_m0_mz / sum_i0,
        m0_intensity=sum_i0,
        m1_intensity=sum_i1,
        m2_hetero_intensity=sum_i2_h,
        m2_c2_intensity=sum_i2_c,
        m2_total_intensity=sum_i2_t,
        r1_obs=sum_i1 / sum_i0,
        r2_hetero_obs=sum_i2_h / sum_i0,
        r2_c2_obs=sum_i2_c / sum_i0,
        r2_total_obs=sum_i2_t / sum_i0,
        m2_resolved=bool(resolved_votes >= (n_valid + 1) // 2),
        n_valid_scans=n_valid,
        n_total_scans=n_total,
        charge=first_charge,
        adduct=first_adduct,
    )


def formula_to_elem11(formula: str | Mapping[str, int] | np.ndarray) -> np.ndarray:
    """Convert a Hill formula string, count dict, or array into float64 ``ELEM11``."""
    if isinstance(formula, np.ndarray):
        arr = np.asarray(formula, dtype=np.float64)
        if arr.shape[-1] == 11:
            return arr
        if arr.shape[-1] == 10:
            out = np.zeros((*arr.shape[:-1], 11), dtype=np.float64)
            out[..., :10] = arr
            return out
        raise ValueError(f"Expected trailing dim 10 or 11 for elem11, got {arr.shape}")

    counts = parse_formula(formula) if isinstance(formula, str) else dict(formula)
    vec = np.zeros(11, dtype=np.float64)
    for elem, idx in _ELEM10_INDEX.items():
        vec[idx] = float(counts.get(elem, 0))
    # RDBE = C - (H + F + Cl + Br + I)/2 + (N + P)/2 + 1
    c, h, n, _, p, _, f, cl, br, iod = vec[:10]
    vec[10] = c - 0.5 * (h + f + cl + br + iod) + 0.5 * (n + p) + 1.0
    return vec


def _apply_adduct_to_elem10(elem10: np.ndarray, adduct: str | None) -> np.ndarray:
    """Adjust neutral element counts by an adduct's neutral-atom delta (clamped >= 0)."""
    if not adduct:
        return elem10
    parsed = parse_adduct(adduct)
    if parsed is None:
        return elem10
    out = elem10.copy()
    if parsed.n_mol != 1:
        out = out * float(parsed.n_mol)
    for elem, delta in parsed.delta:
        idx = _ELEM10_INDEX.get(elem)
        if idx is not None:
            out[..., idx] = np.maximum(0.0, out[..., idx] + float(delta))
    return out


def theoretical_isotope_ratios_batch(
    elem11: np.ndarray,
    *,
    adduct: str | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized exact Poisson-binomial theoretical M+1/M0 and M+2/M0 ratios.

    Args:
        elem11: ``(..., 11)`` or ``(..., 10)`` array of element counts in ``ELEM11`` order.
        adduct: Optional adduct string (e.g. ``"[M+Cl]-"``, ``"[M+CH2O2-H]-"``) whose
            neutral-atom delta is added to the candidate formula before computing ion isotopes.

    Returns:
        Dict with float64 arrays ``r1_total``, ``r1_c13``, ``r2_hetero``, ``r2_c2``, ``r2_total``
        of shape ``elem11.shape[:-1]``.
    """
    arr = np.asarray(elem11, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] not in (10, 11):
        raise ValueError(f"Expected elem11 shape (..., 10|11), got {arr.shape}")
    e10 = np.maximum(arr[..., :10], 0.0)
    e10 = _apply_adduct_to_elem10(e10, adduct)

    # Exact generating-function coefficients of G(x)/P(M0) = prod_e (1 + r1_e x + r2_e x^2)^{n_e}
    # [x^1] = sum_e n_e r1_e
    r1_total = np.einsum("...e,e->...", e10, _R1_ELEM10)
    r1_c13 = e10[..., 0] * _R1_ELEM10[0]

    # [x^2] = sum_e n_e r2_e + 0.5 * ((sum_e n_e r1_e)^2 - sum_e n_e r1_e^2)
    sum_n_r1_sq = np.einsum("...e,e->...", e10, _R1_ELEM10 * _R1_ELEM10)
    r2_double_m1 = 0.5 * np.maximum(0.0, r1_total * r1_total - sum_n_r1_sq)
    r2_hetero = np.einsum("...e,e->...", e10, _R2_HETERO_ELEM10)
    r2_o18 = np.einsum("...e,e->...", e10, _R2_O18_ELEM10)
    r2_c2 = r2_double_m1 + r2_o18
    r2_total = r2_hetero + r2_c2

    return {
        "r1_total": r1_total,
        "r1_c13": r1_c13,
        "r2_hetero": r2_hetero,
        "r2_c2": r2_c2,
        "r2_total": r2_total,
    }


def theoretical_isotope_ratios(
    formula: str | Mapping[str, int] | np.ndarray,
    *,
    adduct: str | None = None,
) -> TheoreticalIsotopeRatios:
    """Exact Poisson-binomial theoretical M+1/M0 and M+2/M0 ratios for one formula."""
    if isinstance(formula, (str, Mapping)):
        counts = parse_formula(formula) if isinstance(formula, str) else dict(formula)
        if adduct:
            parsed = parse_adduct(adduct)
            if parsed is not None:
                if parsed.n_mol != 1:
                    counts = {e: n * parsed.n_mol for e, n in counts.items()}
                for e, d in parsed.delta:
                    counts[e] = max(0, counts.get(e, 0) + d)
        r1_total = 0.0
        sum_n_r1_sq = 0.0
        r2_hetero = 0.0
        r2_o18 = 0.0
        for e, n in counts.items():
            if n <= 0:
                continue
            ab = ISOTOPE_ABUNDANCES.get(e)
            if ab is None or ab[0] <= 0.0:
                continue
            r1 = ab[1] / ab[0]
            r2 = ab[2] / ab[0]
            r1_total += n * r1
            sum_n_r1_sq += n * (r1 * r1)
            if e in ("S", "Cl", "Br", "Si"):
                r2_hetero += n * r2
            elif e == "O":
                r2_o18 += n * r2
        r1_c13 = counts.get("C", 0) * (ISOTOPE_ABUNDANCES["C"][1] / ISOTOPE_ABUNDANCES["C"][0])
        r2_c2 = 0.5 * max(0.0, r1_total * r1_total - sum_n_r1_sq) + r2_o18
        return TheoreticalIsotopeRatios(
            r1_total=float(r1_total),
            r1_c13=float(r1_c13),
            r2_hetero=float(r2_hetero),
            r2_c2=float(r2_c2),
            r2_total=float(r2_hetero + r2_c2),
        )

    e11 = formula_to_elem11(formula)
    res = theoretical_isotope_ratios_batch(e11, adduct=adduct)
    return TheoreticalIsotopeRatios(
        r1_total=float(res["r1_total"]),
        r1_c13=float(res["r1_c13"]),
        r2_hetero=float(res["r2_hetero"]),
        r2_c2=float(res["r2_c2"]),
        r2_total=float(res["r2_total"]),
    )


def student_t_logpdf(
    x: float | np.ndarray,
    loc: float | np.ndarray = 0.0,
    scale: float | np.ndarray = 1.0,
    df: float = 4.0,
) -> float | np.ndarray:
    """Exact Student-t log probability density function (scalar or vectorized numpy)."""
    nu = float(df)
    if nu <= 0.0:
        raise ValueError(f"df must be positive, got {df}")
    log_norm = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    if isinstance(x, np.ndarray) or isinstance(loc, np.ndarray) or isinstance(scale, np.ndarray):
        xa = np.asarray(x, dtype=np.float64)
        la = np.asarray(loc, dtype=np.float64)
        sa = np.maximum(np.asarray(scale, dtype=np.float64), 1e-12)
        z = (xa - la) / sa
        return log_norm - np.log(sa) - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)
    s = max(float(scale), 1e-12)
    z = (float(x) - float(loc)) / s
    return float(log_norm - math.log(s) - 0.5 * (nu + 1.0) * math.log1p((z * z) / nu))


def log_p_iso(
    obs_or_bag: PrecursorIsotopeObs | Sequence[Mapping[str, Any] | tuple[Any, ...]],
    formula: str | Mapping[str, int] | np.ndarray,
    *,
    adduct: str | None = None,
    cfg: IsotopeLikelihoodConfig | None = None,
) -> float:
    """Calibrated precursor isotope log-likelihood ``log_p_iso(bag | formula)``.

    Strictly returns ``0.0`` whenever ``M0`` is absent or unobservable.
    """
    obs = (
        obs_or_bag
        if isinstance(obs_or_bag, PrecursorIsotopeObs)
        else measure_bag_precursor_isotopes(obs_or_bag, adduct=adduct)
    )
    if not obs.m0_present:
        return 0.0

    c = cfg or IsotopeLikelihoodConfig()
    eff_adduct = adduct if adduct is not None else obs.adduct
    theo = theoretical_isotope_ratios(formula, adduct=eff_adduct)

    # Effective noise floor contribution scales inversely with observed M0 intensity
    floor_term = c.noise_floor / max(obs.m0_intensity, 1e-6)

    mu1 = c.m1_transmission * theo.r1_total
    s1 = math.hypot(math.hypot(c.sigma_r1_abs, c.sigma_r1_rel * mu1), floor_term)
    ll = float(student_t_logpdf(obs.r1_obs, loc=mu1, scale=s1, df=c.df))

    if c.use_m2:
        if obs.m2_resolved:
            mu2_h = c.m2_transmission * theo.r2_hetero
            s2_h = math.hypot(math.hypot(c.sigma_r2_abs, c.sigma_r2_rel * mu2_h), floor_term)
            ll_h = float(student_t_logpdf(obs.r2_hetero_obs, loc=mu2_h, scale=s2_h, df=c.df))

            mu2_c = c.m2_transmission * theo.r2_c2
            s2_c = math.hypot(math.hypot(c.sigma_r2_abs, c.sigma_r2_rel * mu2_c), floor_term)
            ll_c = float(student_t_logpdf(obs.r2_c2_obs, loc=mu2_c, scale=s2_c, df=c.df))
            ll += c.m2_weight * (ll_h + ll_c)
        else:
            mu2_t = c.m2_transmission * theo.r2_total
            s2_t = math.hypot(math.hypot(c.sigma_r2_abs, c.sigma_r2_rel * mu2_t), floor_term)
            ll += c.m2_weight * float(student_t_logpdf(obs.r2_total_obs, loc=mu2_t, scale=s2_t, df=c.df))

    return float(ll)


def log_p_iso_batch(
    obs: PrecursorIsotopeObs,
    elem11_batch: np.ndarray,
    *,
    adduct: str | None = None,
    cfg: IsotopeLikelihoodConfig | None = None,
) -> np.ndarray:
    """Vectorized ``log_p_iso`` over a batch of candidate ``ELEM11`` formulas ``(..., 11)``.

    Strictly returns all-zeros float64 array of shape ``elem11_batch.shape[:-1]`` when
    ``obs.m0_present`` is False.
    """
    arr = np.asarray(elem11_batch, dtype=np.float64)
    out_shape = arr.shape[:-1]
    if not obs.m0_present:
        return np.zeros(out_shape, dtype=np.float64)

    c = cfg or IsotopeLikelihoodConfig()
    eff_adduct = adduct if adduct is not None else obs.adduct
    theo = theoretical_isotope_ratios_batch(arr, adduct=eff_adduct)

    floor_sq = (c.noise_floor / max(obs.m0_intensity, 1e-6)) ** 2
    mu1 = c.m1_transmission * theo["r1_total"]
    s1 = np.sqrt(c.sigma_r1_abs**2 + (c.sigma_r1_rel * mu1) ** 2 + floor_sq)
    ll = np.asarray(student_t_logpdf(obs.r1_obs, loc=mu1, scale=s1, df=c.df), dtype=np.float64)

    if c.use_m2:
        if obs.m2_resolved:
            mu2_h = c.m2_transmission * theo["r2_hetero"]
            s2_h = np.sqrt(c.sigma_r2_abs**2 + (c.sigma_r2_rel * mu2_h) ** 2 + floor_sq)
            ll_h = np.asarray(student_t_logpdf(obs.r2_hetero_obs, loc=mu2_h, scale=s2_h, df=c.df), dtype=np.float64)

            mu2_c = c.m2_transmission * theo["r2_c2"]
            s2_c = np.sqrt(c.sigma_r2_abs**2 + (c.sigma_r2_rel * mu2_c) ** 2 + floor_sq)
            ll_c = np.asarray(student_t_logpdf(obs.r2_c2_obs, loc=mu2_c, scale=s2_c, df=c.df), dtype=np.float64)
            ll = ll + c.m2_weight * (ll_h + ll_c)
        else:
            mu2_t = c.m2_transmission * theo["r2_total"]
            s2_t = np.sqrt(c.sigma_r2_abs**2 + (c.sigma_r2_rel * mu2_t) ** 2 + floor_sq)
            ll = ll + c.m2_weight * np.asarray(
                student_t_logpdf(obs.r2_total_obs, loc=mu2_t, scale=s2_t, df=c.df), dtype=np.float64
            )
    return ll


def log_p_ppm(
    pmz_obs: float | np.ndarray,
    pmz_cand: float | np.ndarray,
    delta_ppm_offset: float | np.ndarray = 0.0,
    sigma_ppm: float | np.ndarray = 2.0,
    df: float = 4.0,
) -> float | np.ndarray:
    """Candidate-level precursor mass likelihood using a robust Student-t distribution.

    Sign convention (matching competition ``precursor_error_ppm``):
    ``ppm_err = (pmz_obs - pmz_cand) / pmz_cand * 1e6``
    centered at ``delta_ppm_offset`` with scale ``sigma_ppm`` and ``df`` degrees of freedom.
    """
    if (
        isinstance(pmz_obs, np.ndarray)
        or isinstance(pmz_cand, np.ndarray)
        or isinstance(delta_ppm_offset, np.ndarray)
        or isinstance(sigma_ppm, np.ndarray)
    ):
        obs_a = np.asarray(pmz_obs, dtype=np.float64)
        cand_a = np.maximum(np.asarray(pmz_cand, dtype=np.float64), 1e-9)
        ppm_err = (obs_a - cand_a) / cand_a * 1e6
        return student_t_logpdf(ppm_err, loc=delta_ppm_offset, scale=sigma_ppm, df=df)

    cand_f = max(float(pmz_cand), 1e-9)
    ppm_err = (float(pmz_obs) - cand_f) / cand_f * 1e6
    return float(student_t_logpdf(ppm_err, loc=float(delta_ppm_offset), scale=float(sigma_ppm), df=df))


def estimate_ppm_offset(
    pmz_obs: Sequence[float] | np.ndarray,
    pmz_theo: Sequence[float] | np.ndarray,
    *,
    min_samples: int = 5,
    min_sigma_ppm: float = 0.5,
    max_abs_ppm: float = 50.0,
) -> tuple[float, float]:
    """Robust per-batch / instrument systematic ppm offset & MAD-scale estimator.

    Returns ``(delta_ppm_offset, sigma_ppm)`` computed from finite residuals within
    ``|ppm| <= max_abs_ppm``. Falls back to ``(0.0, 2.0)`` when fewer than ``min_samples``
    valid observations exist.
    """
    obs_a = np.asarray(pmz_obs, dtype=np.float64)
    theo_a = np.asarray(pmz_theo, dtype=np.float64)
    valid = np.isfinite(obs_a) & np.isfinite(theo_a) & (theo_a > 0.0)
    if not np.any(valid):
        return 0.0, 2.0
    ppm = (obs_a[valid] - theo_a[valid]) / theo_a[valid] * 1e6
    ppm = ppm[np.abs(ppm) <= float(max_abs_ppm)]
    if ppm.size < int(min_samples):
        return 0.0, 2.0
    center = float(np.median(ppm))
    mad = float(np.median(np.abs(ppm - center)))
    sigma = max(float(min_sigma_ppm), 1.4826 * mad)
    return center, sigma


def log_p_ppm_bag(
    scan_pmz_obs: Sequence[float] | np.ndarray,
    cand_neutral_mass: float | np.ndarray,
    scan_adducts: Sequence[str],
    *,
    delta_ppm_offset: float = 0.0,
    sigma_ppm: float = 2.0,
    df: float = 4.0,
    reduce: str = "mean",
) -> float | np.ndarray:
    """Aggregate precursor mass Student-t log-likelihood over a multi-scan query bag."""
    if reduce not in ("mean", "sum"):
        raise ValueError(f"reduce must be 'mean' or 'sum', got {reduce!r}")
    is_arr = isinstance(cand_neutral_mass, np.ndarray)
    nm = np.asarray(cand_neutral_mass, dtype=np.float64) if is_arr else float(cand_neutral_mass)

    total = np.zeros_like(nm, dtype=np.float64) if is_arr else 0.0
    n_valid = 0
    for pmz, add in zip(scan_pmz_obs, scan_adducts, strict=True):
        parsed = parse_adduct(str(add))
        if parsed is None:
            continue
        if is_arr:
            pmz_cand = (parsed.n_mol * nm + parsed.delta_mass - parsed.charge * 0.000548579909065) / abs(parsed.charge)
            total = total + np.asarray(
                log_p_ppm(float(pmz), pmz_cand, delta_ppm_offset=delta_ppm_offset, sigma_ppm=sigma_ppm, df=df),
                dtype=np.float64,
            )
        else:
            pmz_cand = parsed.ion_mz(float(nm))
            total = float(total) + float(
                log_p_ppm(float(pmz), pmz_cand, delta_ppm_offset=delta_ppm_offset, sigma_ppm=sigma_ppm, df=df)
            )
        n_valid += 1

    if n_valid == 0:
        return total
    return total / float(n_valid) if reduce == "mean" else total


def verify_enveda_np_examples(
    train_parquet: Path = Path("data/raw/competition/train.parquet"),
    structures_parquet: Path = Path("data/db/structures.parquet"),
    *,
    ppm_pool_window: float = 10.0,
    m0_min_intensity: float = 0.02,
) -> dict[str, Any]:
    """Fast (<30s) CPU verification of precursor isotope & Student-t ppm physics on enveda-np-examples (250q).

    Measures:
      (a) Fraction of queries/scans with observable M0 and M+1, and Pearson/Spearman r
          between observed M+1/M0 and true Carbon count (and theoretical R1).
      (b) Median |ppm|, systematic ppm offset, MAD sigma, and post-offset median |ppm|.
      (c) Strict leave-one-molecule-out (zero-leak) formula discrimination against real
          competing DB formulas within ±10 ppm (uncentered ppm vs offset-centered Student-t
          ppm vs isotope alone vs combined ppm + isotope).
    """
    import polars as pl

    t0 = time.perf_counter()
    df = (
        pl.scan_parquet(train_parquet)
        .filter(pl.col("ingest_lib") == "enveda-np-examples")
        .select(
            [
                "inchikey14",
                "molecular_formula",
                "adduct",
                "precursor_mz",
                "ms2_mzs",
                "ms2_normalized_intensities",
            ]
        )
        .collect()
    )

    by_mol: dict[str, list[dict[str, Any]]] = {}
    for row in df.iter_rows(named=True):
        by_mol.setdefault(str(row["inchikey14"]), []).append(row)

    # Precompute unique DB formulas sorted by neutral mass for exact ±10 ppm rival lookup
    db_formulas_df = (
        pl.scan_parquet(structures_parquet)
        .select(["formula"])
        .drop_nulls()
        .unique()
        .collect()
    )
    db_form_list: list[str] = []
    db_mass_list: list[float] = []
    db_e11_list: list[np.ndarray] = []
    for fstr in db_formulas_df["formula"].to_list():
        try:
            fc = parse_formula(fstr)
            if any(e not in MONOISOTOPIC for e in fc):
                continue
            m = formula_mass(fc)
        except Exception:
            continue
        db_form_list.append(fstr)
        db_mass_list.append(m)
        db_e11_list.append(formula_to_elem11(fc))

    db_masses = np.asarray(db_mass_list, dtype=np.float64)
    order = np.argsort(db_masses)
    db_masses = db_masses[order]
    db_forms = [db_form_list[i] for i in order.tolist()]
    db_e11 = np.asarray([db_e11_list[i] for i in order.tolist()], dtype=np.float64)

    # Per-molecule observations
    mol_keys = sorted(by_mol.keys())
    mol_records: list[dict[str, Any]] = []
    all_scan_ppm: list[float] = []
    mol_ppm_medians: list[float] = []

    for ik in mol_keys:
        rows = by_mol[ik]
        true_formula = str(rows[0]["molecular_formula"])
        true_fc = parse_formula(true_formula)
        true_mass = formula_mass(true_fc)
        true_e11 = formula_to_elem11(true_fc)
        true_nc = int(true_fc.get("C", 0))
        true_theo = theoretical_isotope_ratios(true_fc)

        bag_obs = measure_bag_precursor_isotopes(rows, m0_min_intensity=m0_min_intensity)

        scan_ppms: list[float] = []
        valid_pmzs: list[float] = []
        valid_adducts: list[str] = []
        for r in rows:
            ad = parse_adduct(str(r["adduct"]))
            if ad is None:
                continue
            theo_mz = ad.ion_mz(true_mass)
            ppm = (float(r["precursor_mz"]) - theo_mz) / theo_mz * 1e6
            scan_ppms.append(ppm)
            all_scan_ppm.append(ppm)
            valid_pmzs.append(float(r["precursor_mz"]))
            valid_adducts.append(str(r["adduct"]))

        mol_ppm_medians.append(float(np.median(scan_ppms)) if scan_ppms else 0.0)
        mol_records.append(
            {
                "ik14": ik,
                "formula": true_formula,
                "mass": true_mass,
                "e11": true_e11,
                "nC": true_nc,
                "r1_theo": true_theo.r1_total,
                "bag_obs": bag_obs,
                "scan_ppms": scan_ppms,
                "valid_pmzs": valid_pmzs,
                "valid_adducts": valid_adducts,
            }
        )

    # (a) Observable M0 / M+1 and correlation with true Carbon count
    obs_m0 = [m for m in mol_records if m["bag_obs"].m0_present]
    obs_m1 = [m for m in obs_m0 if m["bag_obs"].r1_obs > 0.0]
    r1_vals = np.array([m["bag_obs"].r1_obs for m in obs_m1], dtype=np.float64)
    nc_vals = np.array([m["nC"] for m in obs_m1], dtype=np.float64)
    r1_theo_vals = np.array([m["r1_theo"] for m in obs_m1], dtype=np.float64)
    corr_nc = float(np.corrcoef(r1_vals, nc_vals)[0, 1]) if len(obs_m1) >= 2 else float("nan")
    corr_r1_theo = float(np.corrcoef(r1_vals, r1_theo_vals)[0, 1]) if len(obs_m1) >= 2 else float("nan")
    med_attenuation = float(np.median(r1_vals / np.maximum(r1_theo_vals, 1e-6))) if len(obs_m1) > 0 else float("nan")

    # (b) PPM error distribution & systematic center
    scan_ppm_arr = np.asarray(all_scan_ppm, dtype=np.float64)
    sys_offset = float(np.median(scan_ppm_arr))
    mad_sigma = max(0.5, 1.4826 * float(np.median(np.abs(scan_ppm_arr - sys_offset))))
    med_abs_ppm_raw = float(np.median(np.abs(scan_ppm_arr)))
    med_abs_ppm_centered = float(np.median(np.abs(scan_ppm_arr - sys_offset)))

    # (c) Strict leave-one-molecule-out formula discrimination against ±10 ppm DB formulas
    mol_ppm_arr = np.asarray(mol_ppm_medians, dtype=np.float64)
    n_q = len(mol_records)
    iso_cfg = IsotopeLikelihoodConfig(m1_transmission=0.80, m2_transmission=0.75)

    arms = ("ppm_uncentered", "ppm_student_t_offset", "iso_only", "ppm_plus_iso")
    rr_acc: dict[str, list[float]] = {a: [] for a in arms}
    top1_acc: dict[str, list[float]] = {a: [] for a in arms}
    pool_sizes: list[int] = []

    for qi, rec in enumerate(mol_records):
        # Leave-one-molecule-out offset and scale estimate (strictly zero-leak)
        other_ppms = np.delete(mol_ppm_arr, qi)
        lomo_offset = float(np.median(other_ppms))
        lomo_sigma = max(0.5, 1.4826 * float(np.median(np.abs(other_ppms - lomo_offset))))

        # Collect competing DB formulas within ±ppm_pool_window of inferred neutral mass
        inferred_nm = []
        for pmz, add in zip(rec["valid_pmzs"], rec["valid_adducts"], strict=True):
            ad = parse_adduct(add)
            if ad is not None:
                inferred_nm.append(ad.neutral_mass(pmz))
        nm_est = float(np.median(inferred_nm)) if inferred_nm else rec["mass"]
        dm = nm_est * (ppm_pool_window * 1e-6)
        lo_idx = int(np.searchsorted(db_masses, nm_est - dm, side="left"))
        hi_idx = int(np.searchsorted(db_masses, nm_est + dm, side="right"))

        cand_forms = list(db_forms[lo_idx:hi_idx])
        cand_masses = db_masses[lo_idx:hi_idx]
        cand_e11 = db_e11[lo_idx:hi_idx]

        # Ensure truth formula is in the candidate pool for exact formula-ranking comparison
        if rec["formula"] not in cand_forms:
            cand_forms.append(rec["formula"])
            cand_masses = np.append(cand_masses, rec["mass"])
            cand_e11 = np.vstack([cand_e11, rec["e11"][None, :]]) if cand_e11.size else rec["e11"][None, :]

        truth_pos = cand_forms.index(rec["formula"])
        pool_sizes.append(len(cand_forms))

        s_ppm_raw = np.asarray(
            log_p_ppm_bag(
                rec["valid_pmzs"],
                cand_masses,
                rec["valid_adducts"],
                delta_ppm_offset=0.0,
                sigma_ppm=lomo_sigma,
                df=4.0,
                reduce="mean",
            ),
            dtype=np.float64,
        )
        s_ppm_off = np.asarray(
            log_p_ppm_bag(
                rec["valid_pmzs"],
                cand_masses,
                rec["valid_adducts"],
                delta_ppm_offset=lomo_offset,
                sigma_ppm=lomo_sigma,
                df=4.0,
                reduce="mean",
            ),
            dtype=np.float64,
        )
        s_iso = log_p_iso_batch(rec["bag_obs"], cand_e11, cfg=iso_cfg)
        s_comb = s_ppm_off + s_iso

        for name, scores in (
            ("ppm_uncentered", s_ppm_raw),
            ("ppm_student_t_offset", s_ppm_off),
            ("iso_only", s_iso),
            ("ppm_plus_iso", s_comb),
        ):
            t_score = scores[truth_pos]
            # Strict tie-aware rank (optimistic? no: midpoint / conservative: count strictly greater + 1,
            # plus 0.5 * ties excluding self for unbiased tie handling)
            n_gt = int(np.sum(scores > t_score + 1e-12))
            n_eq = int(np.sum(np.abs(scores - t_score) <= 1e-12)) - 1
            rank = 1.0 + n_gt + 0.5 * n_eq
            rr_acc[name].append(1.0 / rank if rank <= 25.0 else 0.0)
            top1_acc[name].append(1.0 if (n_gt == 0 and n_eq == 0) else (1.0 / (1.0 + n_eq) if n_gt == 0 else 0.0))

    elapsed = time.perf_counter() - t0
    return {
        "n_queries": n_q,
        "n_scans": int(len(df)),
        "elapsed_s": round(elapsed, 2),
        "isotope": {
            "m0_observable_queries": len(obs_m0),
            "m0_observable_frac": round(len(obs_m0) / max(n_q, 1), 4),
            "m1_observable_queries": len(obs_m1),
            "m1_observable_frac": round(len(obs_m1) / max(n_q, 1), 4),
            "pearson_r_m1_vs_true_C": round(corr_nc, 4),
            "pearson_r_m1_vs_theo_r1": round(corr_r1_theo, 4),
            "median_m1_transmission_obs_over_theo": round(med_attenuation, 4),
        },
        "ppm": {
            "systematic_offset_ppm": round(sys_offset, 4),
            "mad_sigma_ppm": round(mad_sigma, 4),
            "median_abs_ppm_raw": round(med_abs_ppm_raw, 4),
            "median_abs_ppm_after_offset": round(med_abs_ppm_centered, 4),
        },
        "formula_discrimination_lomo": {
            "ppm_pool_window": ppm_pool_window,
            "median_rival_formulas": float(np.median(pool_sizes)),
            "mean_rival_formulas": round(float(np.mean(pool_sizes)), 2),
            "arms": {
                a: {
                    "top1": round(float(np.mean(top1_acc[a])), 4),
                    "mrr25": round(float(np.mean(rr_acc[a])), 4),
                }
                for a in arms
            },
            "delta_offset_vs_uncentered_mrr25": round(
                float(np.mean(rr_acc["ppm_student_t_offset"]) - np.mean(rr_acc["ppm_uncentered"])), 4
            ),
            "delta_comb_vs_ppm_offset_mrr25": round(
                float(np.mean(rr_acc["ppm_plus_iso"]) - np.mean(rr_acc["ppm_student_t_offset"])), 4
            ),
            "delta_comb_vs_uncentered_mrr25": round(
                float(np.mean(rr_acc["ppm_plus_iso"]) - np.mean(rr_acc["ppm_uncentered"])), 4
            ),
        },
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Verify precursor isotope & Student-t ppm physics on enveda-np-examples")
    parser.add_argument("--train-parquet", type=Path, default=Path("data/raw/competition/train.parquet"))
    parser.add_argument("--structures-parquet", type=Path, default=Path("data/db/structures.parquet"))
    parser.add_argument("--ppm-window", type=float, default=10.0)
    parser.add_argument("--m0-min-intensity", type=float, default=0.02)
    args = parser.parse_args()
    res = verify_enveda_np_examples(
        train_parquet=args.train_parquet,
        structures_parquet=args.structures_parquet,
        ppm_pool_window=args.ppm_window,
        m0_min_intensity=args.m0_min_intensity,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _main()
