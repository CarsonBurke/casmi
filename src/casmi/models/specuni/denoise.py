from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.models.e2s.kpack import PackedSpectra

RINGING_MIN_DA: float = 0.05
RINGING_MAX_DA: float = 0.55

ABOVE_PMZ_DA: float = 0.45

DEFECT_POS_SLOPE: float = 0.00112
DEFECT_POS_INTERCEPT: float = 0.04
DEFECT_NEG_SLOPE: float = 0.00105
DEFECT_NEG_INTERCEPT: float = 0.04


@dataclass(frozen=True)
class DenoiseConfig:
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
