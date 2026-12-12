"""Pure-physics MS/MS spectrum denoising filters (ZERO learned parameters).

Targets two exact physical failure modes discovered in Forward-v6 Phase 0 forensic anatomy
(`docs/experiments/2026-12-01_forward-v6_richlosses-phase0.md`):
  1. Filter A — Precursor Ringing / Saturation Sidelobes:
     Peaks with `0.05 Da < |mz - pmz| < 0.55 Da` are physically impossible neutral losses or
     gains (smallest real neutral loss is H = 1.0078 Da) and represent QTOF/Orbitrap ringing.
  2. Filter B — Above-Precursor Noise / Isotopes:
     Peaks with `mz > pmz + 0.45 Da` are not monoisotopic MS2 fragment ions (primarily
     `[M+Na+1]` / `[M+H+1]` C13 precursor isotopes at `pmz + 1.003 Da` and above-precursor noise).
  3. Filter C — Chemically Impossible Mass-Defect FT Electronic Noise:
     For singly-charged (`|charge| == 1`) organic + halogenated + sodiated/potassiated ions
     (`C, H, N, O, P, S, F, Cl, Br, I, Na, K`), exact monoisotopic masses are bounded in
     fractional mass `frac = mz - floor(mz)` by:
       - Positive defect (max H/C saturated alkanes/amines): `frac <= 0.00112 * mz + 0.04`
       - Negative defect (brominated/iodinated/chlorinated/phosphorylated):
         `frac >= 1.0 - (0.00105 * mz + 0.04)`
     Peaks strictly inside the forbidden gap `(max_pos, 1.0 - max_neg)` (which exists for
     `mz < ~424 Da`) are chemically impossible non-organic FT/electronic noise peaks.
     Multiply-charged spectra (`|charge| != 1`) are exempt from Filter C because `1/z`
     fractional masses are physically valid.

Safety guard:
  Never drop a scan below `min_peaks_keep` (default 2) peaks or zero total weight; if a
  filter would do so, fall back to the unfiltered scan. Remaining peaks are cleanly
  renormalized to `sum(w) = 1.0` BEFORE `p_max = 160` peak selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.e2s.kpack import PackedSpectra

# Filter A: Precursor ringing / saturation sidelobe band (Da)
RINGING_MIN_DA: float = 0.05
RINGING_MAX_DA: float = 0.55

# Filter B: Above-precursor cutoff (Da)
ABOVE_PMZ_DA: float = 0.45

# Filter C: Conservative pure-physics mass-defect envelope for C,H,N,O,P,S,F,Cl,Br,I,Na,K (|z| == 1)
# Max positive defect slope: saturated alkane CH2 (+0.01565 / 14.01565 = +0.0011166 Da/Da) + margin
DEFECT_POS_SLOPE: float = 0.00112
DEFECT_POS_INTERCEPT: float = 0.04
# Max negative defect slope: Br (-0.08166 / 78.9183 = -0.001035 Da/Da), Cl, S, P, K, I + margin
DEFECT_NEG_SLOPE: float = 0.00105
DEFECT_NEG_INTERCEPT: float = 0.04


@dataclass(frozen=True)
class DenoiseConfig:
    """Configuration for pure-physics MS/MS spectrum denoising."""

    filter_ringing: bool = False
    filter_above_pmz: bool = False
    filter_mass_defect: bool = False
    min_peaks_keep: int = 2
    ringing_min_da: float = RINGING_MIN_DA
    ringing_max_da: float = RINGING_MAX_DA
    above_pmz_da: float = ABOVE_PMZ_DA
    defect_pos_slope: float = DEFECT_POS_SLOPE
    defect_pos_intercept: float = DEFECT_POS_INTERCEPT
    defect_neg_slope: float = DEFECT_NEG_SLOPE
    defect_neg_intercept: float = DEFECT_NEG_INTERCEPT

    @property
    def enabled(self) -> bool:
        return bool(self.filter_ringing or self.filter_above_pmz or self.filter_mass_defect)

    @property
    def name(self) -> str:
        parts = []
        if self.filter_ringing:
            parts.append("A")
        if self.filter_above_pmz:
            parts.append("B")
        if self.filter_mass_defect:
            parts.append("C")
        return "+".join(parts) if parts else "raw"

    @classmethod
    def from_mode(cls, mode: str) -> DenoiseConfig:
        m = mode.strip().lower().replace("+", "")
        if m in ("", "raw", "none", "off"):
            return cls()
        if m == "a":
            return cls(filter_ringing=True)
        if m == "b":
            return cls(filter_above_pmz=True)
        if m == "c":
            return cls(filter_mass_defect=True)
        if m == "ab":
            return cls(filter_ringing=True, filter_above_pmz=True)
        if m == "ac":
            return cls(filter_ringing=True, filter_mass_defect=True)
        if m == "bc":
            return cls(filter_above_pmz=True, filter_mass_defect=True)
        if m == "abc":
            return cls(filter_ringing=True, filter_above_pmz=True, filter_mass_defect=True)
        raise ValueError(f"Unknown denoise mode: {mode!r} (expected raw, A, B, C, AB, AC, BC, ABC)")


def ringing_valid_mask(
    mz: np.ndarray,
    pmz: float,
    *,
    min_da: float = RINGING_MIN_DA,
    max_da: float = RINGING_MAX_DA,
) -> np.ndarray:
    """Filter A: True for peaks NOT in the precursor ringing sidelobe band `min_da < |mz - pmz| < max_da`."""
    mz_f = np.asarray(mz, dtype=np.float64)
    if not np.isfinite(pmz) or pmz <= 0.0:
        return np.ones(mz_f.shape, dtype=bool)
    delta = np.abs(mz_f - float(pmz))
    is_ringing = (delta > float(min_da)) & (delta < float(max_da))
    return ~is_ringing


def above_pmz_valid_mask(
    mz: np.ndarray,
    pmz: float,
    *,
    above_da: float = ABOVE_PMZ_DA,
) -> np.ndarray:
    """Filter B: True for peaks with `mz <= pmz + above_da`."""
    mz_f = np.asarray(mz, dtype=np.float64)
    if not np.isfinite(pmz) or pmz <= 0.0:
        return np.ones(mz_f.shape, dtype=bool)
    return mz_f <= (float(pmz) + float(above_da))


def mass_defect_valid_mask(
    mz: np.ndarray,
    *,
    charge: int = 1,
    pos_slope: float = DEFECT_POS_SLOPE,
    pos_intercept: float = DEFECT_POS_INTERCEPT,
    neg_slope: float = DEFECT_NEG_SLOPE,
    neg_intercept: float = DEFECT_NEG_INTERCEPT,
) -> np.ndarray:
    """Filter C: True for peaks inside the chemically allowed mass-defect envelope for `|charge| == 1`."""
    mz_f = np.asarray(mz, dtype=np.float64)
    if abs(int(charge)) != 1:
        return np.ones(mz_f.shape, dtype=bool)
    frac = mz_f - np.floor(mz_f)
    max_pos = float(pos_slope) * mz_f + float(pos_intercept)
    max_neg = float(neg_slope) * mz_f + float(neg_intercept)
    return (frac <= max_pos) | (frac >= (1.0 - max_neg))


def scan_keep_mask(
    mz: np.ndarray,
    pmz: float,
    cfg: DenoiseConfig,
    *,
    charge: int = 1,
) -> np.ndarray:
    """Compute boolean keep mask for a single scan BEFORE safety fallback."""
    mz_f = np.asarray(mz, dtype=np.float64)
    keep = np.ones(mz_f.shape, dtype=bool)
    if cfg.filter_ringing:
        keep &= ringing_valid_mask(mz_f, pmz, min_da=cfg.ringing_min_da, max_da=cfg.ringing_max_da)
    if cfg.filter_above_pmz:
        keep &= above_pmz_valid_mask(mz_f, pmz, above_da=cfg.above_pmz_da)
    if cfg.filter_mass_defect:
        keep &= mass_defect_valid_mask(
            mz_f,
            charge=charge,
            pos_slope=cfg.defect_pos_slope,
            pos_intercept=cfg.defect_pos_intercept,
            neg_slope=cfg.defect_neg_slope,
            neg_intercept=cfg.defect_neg_intercept,
        )
    return keep


def denoise_scan(
    mz: np.ndarray,
    w: np.ndarray,
    pmz: float,
    cfg: DenoiseConfig,
    *,
    charge: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply pure-physics denoising to a single scan with `< min_peaks_keep` safety guard.

    Returns `(mz_kept, w_kept_renorm, keep_local_idx)` where `sum(w_kept_renorm) == 1.0`
    (when input weights are positive) and `keep_local_idx` maps each kept peak back to its
    0-based index in the input scan.
    """
    mz_arr = np.asarray(mz, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float32)
    n = len(mz_arr)
    if n == 0 or not cfg.enabled:
        w_sum = float(w_arr.sum())
        w_out = (w_arr / w_sum).astype(np.float32) if (n > 0 and w_sum > 0.0) else w_arr.copy()
        return mz_arr.copy(), w_out, np.arange(n, dtype=np.int64)

    keep = scan_keep_mask(mz_arr, pmz, cfg, charge=charge)
    n_keep = int(keep.sum())
    w_keep_sum = float(w_arr[keep].sum()) if n_keep > 0 else 0.0

    # Safety guard: never drop a scan below min_peaks_keep (or zero weight)
    if n_keep < min(int(cfg.min_peaks_keep), n) or w_keep_sum <= 0.0:
        w_sum = float(w_arr.sum())
        w_out = (w_arr / w_sum).astype(np.float32) if w_sum > 0.0 else w_arr.copy()
        return mz_arr.copy(), w_out, np.arange(n, dtype=np.int64)

    idx = np.flatnonzero(keep).astype(np.int64)
    w_out = (w_arr[idx].astype(np.float64) / float(w_arr[idx].astype(np.float64).sum())).astype(np.float32)
    return mz_arr[idx].copy(), w_out, idx


def denoise_packed_spectra(
    spectra: PackedSpectra,
    cfg: DenoiseConfig,
) -> tuple[PackedSpectra, np.ndarray | None, dict[str, float]]:
    """Apply pure-physics denoising to every kept scan in a `PackedSpectra` in memory.

    Returns `(denoised_spectra, orig_local_idx, stats)`:
      - `denoised_spectra`: new `PackedSpectra` with dropped peaks removed, weights cleanly
        renormalized to `sum(w) = 1.0` per scan, and `feat=None` (so Head 1 recomputes exact
        peak features on the denoised peaks on GPU if needed).
      - `orig_local_idx`: 1D `int64` array aligned with `denoised_spectra.mz` giving each kept
        peak's original 0-based local index inside its scan (for `LibrarySidecar` RAG lookup).
        `None` when `not cfg.enabled`.
      - `stats`: summary dict of scans processed, safety fallbacks, peak drop %, weight drop %.
    """
    if not cfg.enabled:
        return spectra, None, {
            "mode": "raw",
            "scans": int(np.asarray(spectra.kept).sum()),
            "fallback_scans": 0,
            "peaks_in": int(len(spectra.mz)),
            "peaks_out": int(len(spectra.mz)),
            "peak_drop_frac": 0.0,
            "weight_drop_frac": 0.0,
        }

    off = np.asarray(spectra.off, dtype=np.int64)
    mz_all = np.asarray(spectra.mz, dtype=np.float64)
    w_all = np.asarray(spectra.w, dtype=np.float32)
    pmz_all = np.asarray(spectra.precursor_mz, dtype=np.float64)
    chg_all = np.asarray(spectra.charge, dtype=np.int64)
    kept_all = np.asarray(spectra.kept, dtype=bool)
    n_spec = len(kept_all)

    new_lens = np.zeros(n_spec, dtype=np.int64)
    mz_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []

    n_scans = 0
    n_fallback = 0
    peaks_in = 0
    peaks_out = 0
    weight_in = 0.0
    weight_dropped = 0.0

    for s in np.flatnonzero(kept_all):
        s_i = int(s)
        p0, p1 = int(off[s_i]), int(off[s_i + 1])
        nk = p1 - p0
        if nk <= 0:
            continue
        n_scans += 1
        peaks_in += nk
        mz_s = mz_all[p0:p1]
        w_s = w_all[p0:p1]
        w_s_sum = float(w_s.sum())
        weight_in += w_s_sum
        pmz_s = float(pmz_all[s_i])
        chg_s = int(chg_all[s_i])

        keep = scan_keep_mask(mz_s, pmz_s, cfg, charge=chg_s)
        n_keep = int(keep.sum())
        w_keep_sum = float(w_s[keep].sum()) if n_keep > 0 else 0.0

        if n_keep == nk:
            idx = np.arange(nk, dtype=np.int64)
            mz_out = mz_s
            w_out = w_s
        elif n_keep < min(int(cfg.min_peaks_keep), nk) or w_keep_sum <= 0.0:
            if n_keep < nk:
                n_fallback += 1
            idx = np.arange(nk, dtype=np.int64)
            w_out = (w_s.astype(np.float64) / w_s_sum).astype(np.float32) if w_s_sum > 0.0 else w_s.copy()
            mz_out = mz_s
        else:
            idx = np.flatnonzero(keep).astype(np.int64)
            mz_out = mz_s[idx]
            w_sub = w_s[idx].astype(np.float64)
            w_out = (w_sub / float(w_sub.sum())).astype(np.float32)
            weight_dropped += max(0.0, w_s_sum - w_keep_sum)

        new_lens[s_i] = len(idx)
        peaks_out += len(idx)
        mz_chunks.append(mz_out)
        w_chunks.append(w_out)
        idx_chunks.append(idx)

    new_off = np.r_[0, np.cumsum(new_lens)].astype(np.int64)
    new_mz = np.concatenate(mz_chunks).astype(np.float64) if mz_chunks else np.zeros(0, dtype=np.float64)
    new_w = np.concatenate(w_chunks).astype(np.float32) if w_chunks else np.zeros(0, dtype=np.float32)
    orig_local_idx = np.concatenate(idx_chunks).astype(np.int64) if idx_chunks else np.zeros(0, dtype=np.int64)

    new_spectra = PackedSpectra(
        mz=new_mz,
        w=new_w,
        off=new_off,
        feat=None,
        adduct_id=spectra.adduct_id,
        lib_id=spectra.lib_id,
        domain_id=spectra.domain_id,
        ce=spectra.ce,
        precursor_mz=spectra.precursor_mz,
        charge=spectra.charge,
        carrier_mass=spectra.carrier_mass,
        carrier_h=spectra.carrier_h,
        kept=spectra.kept,
    )
    stats = {
        "mode": cfg.name,
        "scans": int(n_scans),
        "fallback_scans": int(n_fallback),
        "peaks_in": int(peaks_in),
        "peaks_out": int(peaks_out),
        "peak_drop_frac": round(1.0 - peaks_out / max(1, peaks_in), 5),
        "weight_drop_frac": round(weight_dropped / max(1e-12, weight_in), 5),
    }
    return new_spectra, orig_local_idx, stats
