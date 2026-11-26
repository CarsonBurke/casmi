"""Carrier-class ModiFinder peak-shift alignment and leak-free analog store for `writer-analog`.

Four ion carrier classes separate protonated, sodiated, potassiated, and deprotonated fragments so ModiFinder's
unshifted (`|m_q - m_r| <= tol`) and precursor-shifted (`|m_q - delta_M - m_r| <= tol`) matching never mixes
incompatible charge carriers (e.g. [M+Na]+ vs [M+H]+, which differ by +21.98194 Da).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from numba import njit

N_CARRIERS = 4  # 0: pos_H, 1: pos_Na, 2: pos_K, 3: neg_H
TOL_PPM = 15.0
TOL_DA_MIN = 0.005  # 5 mDa floor (max(15 ppm, 5 mDa) resolves 36.4 mDa CH4<->O and 12.6 mDa NH<->CH3)


def carrier_of_adduct(name: str) -> int:
    """Map an adduct string to its ion carrier class: 0=pos_H, 1=pos_Na, 2=pos_K, 3=neg_H."""
    if name.endswith("-"):
        return 3
    if "+Na" in name or "+2Na" in name:
        return 1
    if "+K" in name or "+2K" in name:
        return 2
    return 0


def adduct_carrier_table(adduct_names: list[str] | tuple[str, ...]) -> np.ndarray:
    """(len(adduct_names),) int8 lookup table from adduct id to carrier class 0..3."""
    return np.array([carrier_of_adduct(n) for n in adduct_names], dtype=np.int8)


@njit(cache=True, nogil=True)
def _match_sorted(mz: float, arr_mz: np.ndarray, arr_w: np.ndarray, lo: int, hi: int, tol: float) -> tuple[float, float]:
    """Best-intensity match in sorted `arr_mz[lo:hi]` within `+-tol` of `mz`. Returns `(w, signed_err / tol)`."""
    if hi <= lo:
        return 0.0, 0.0
    # Binary search for first element >= mz - tol
    left, right = lo, hi
    target = mz - tol
    while left < right:
        mid = (left + right) >> 1
        if arr_mz[mid] < target:
            left = mid + 1
        else:
            right = mid
    best_w = 0.0
    best_err = 0.0
    i = left
    upper = mz + tol
    while i < hi and arr_mz[i] <= upper:
        w = float(arr_w[i])
        if w > best_w:
            best_w = w
            best_err = (float(arr_mz[i]) - mz) / tol
        i += 1
    return best_w, best_err


@njit(cache=True, nogil=True)
def fill_peak_analog(
    ev_i: int,
    ctx_i: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    q_mass: float,
    a_mols: np.ndarray,
    a_masses: np.ndarray,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
    out_p_analog: np.ndarray,
    out_frac: np.ndarray,
) -> None:
    """Fill `out_p_analog[ctx_i, :q_peaks, r, 4]` = `(direct_w, direct_err, shift_w, shift_err)` and
    `out_frac[ctx_i, r, 2]` = `(frac_direct_w, frac_shift_w)` for `r in 0..K-1`, reading query peaks from row `ev_i`.

    `a_mols[r] < 0` denotes an absent/padded analog slot. Matching runs strictly within the query peak's carrier class,
    and `shift_match` fires whenever `|delta_M| > 2 * tol` (resolving isobaric edits down to ~10 mDa)."""
    K = len(a_mols)
    total_w = 0.0
    for j in range(q_peaks):
        total_w += float(p_w[ev_i, j])
    if total_w <= 0.0:
        return
    for r in range(K):
        m = int(a_mols[r])
        if m < 0:
            continue
        dm = q_mass - float(a_masses[r])
        abs_dm = dm if dm >= 0.0 else -dm
        d_sum = 0.0
        s_sum = 0.0
        for j in range(q_peaks):
            sl = int(p_slot[ev_i, j])
            ad = int(s_adduct[ev_i, sl])
            if ad < 0 or ad >= len(adduct_carrier):
                continue
            cc = int(adduct_carrier[ad])
            lo = int(cc_off[m * N_CARRIERS + cc])
            hi = int(cc_off[m * N_CARRIERS + cc + 1])
            if hi <= lo:
                continue
            mz = float(p_mz[ev_i, j])
            tol = max(TOL_PPM * 1e-6 * mz, TOL_DA_MIN)
            dw, de = _match_sorted(mz, cc_mz, cc_w, lo, hi, tol)
            out_p_analog[ctx_i, j, r, 0] = dw
            out_p_analog[ctx_i, j, r, 1] = de
            if dw > 0.0:
                d_sum += float(p_w[ev_i, j])
            if abs_dm > 2.0 * tol and (mz - dm) > 10.0:
                sw, se = _match_sorted(mz - dm, cc_mz, cc_w, lo, hi, tol)
                out_p_analog[ctx_i, j, r, 2] = sw
                out_p_analog[ctx_i, j, r, 3] = se
                if sw > 0.0:
                    s_sum += float(p_w[ev_i, j])
        out_frac[ctx_i, r, 0] = d_sum / total_w
        out_frac[ctx_i, r, 1] = s_sum / total_w


@njit(cache=True, nogil=True)
def _has_match_sorted(mz: float, arr_mz: np.ndarray, lo: int, hi: int, tol: float) -> bool:
    """Whether any sorted `arr_mz[lo:hi]` lies within `+-tol` of `mz`."""
    if hi <= lo:
        return False
    left, right = lo, hi
    target = mz - tol
    while left < right:
        mid = (left + right) >> 1
        if arr_mz[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left < hi and arr_mz[left] <= mz + tol


@njit(cache=True, nogil=True)
def fill_decoy_absent(
    ev_i: int,
    ctx_i: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    q_mass: float,
    a_mols: np.ndarray,
    a_masses: np.ndarray,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
    out_absent: np.ndarray,
) -> None:
    """Fill `out_absent[ctx_i, r]` = fraction of analog/seed `r`'s peak weight (across carrier classes acquired in the
    query) that has neither a direct (`|m_q - m_a| <= tol`) nor shifted (`|m_q - (m_a + dm)| <= tol`) match in the
    query spectrum. Captures contradicted/absent seed fragments that `frac_direct_w` alone misses."""
    if q_peaks <= 0:
        return
    # Group & sort query peaks by carrier class 0..N_CARRIERS-1
    q_cnt = np.zeros(N_CARRIERS, np.int32)
    q_cc_mz = np.empty((N_CARRIERS, q_peaks), np.float64)
    for j in range(q_peaks):
        sl = int(p_slot[ev_i, j])
        ad = int(s_adduct[ev_i, sl])
        if ad < 0 or ad >= len(adduct_carrier):
            continue
        cc = int(adduct_carrier[ad])
        c = q_cnt[cc]
        q_cc_mz[cc, c] = float(p_mz[ev_i, j])
        q_cnt[cc] = c + 1
    for cc in range(N_CARRIERS):
        if q_cnt[cc] > 1:
            q_cc_mz[cc, : q_cnt[cc]].sort()

    K = len(a_mols)
    for r in range(K):
        m = int(a_mols[r])
        if m < 0:
            continue
        dm = q_mass - float(a_masses[r])
        abs_dm = dm if dm >= 0.0 else -dm
        total_aw = 0.0
        absent_aw = 0.0
        for cc in range(N_CARRIERS):
            n_q = int(q_cnt[cc])
            if n_q <= 0:
                continue
            lo = int(cc_off[m * N_CARRIERS + cc])
            hi = int(cc_off[m * N_CARRIERS + cc + 1])
            if hi <= lo:
                continue
            q_arr = q_cc_mz[cc]
            for k in range(lo, hi):
                amz = float(cc_mz[k])
                aw = float(cc_w[k])
                if aw <= 0.0:
                    continue
                total_aw += aw
                tol = max(TOL_PPM * 1e-6 * amz, TOL_DA_MIN)
                hit = _has_match_sorted(amz, q_arr, 0, n_q, tol)
                if not hit and abs_dm > 2.0 * tol and (amz + dm) > 10.0:
                    tol_s = max(TOL_PPM * 1e-6 * (amz + dm), TOL_DA_MIN)
                    hit = _has_match_sorted(amz + dm, q_arr, 0, n_q, tol_s)
                if not hit:
                    absent_aw += aw
        out_absent[ctx_i, r] = (absent_aw / total_aw) if total_aw > 0.0 else 0.0


@njit(cache=True, nogil=True)
def calc_carrier_cos(
    ev_i: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    m: int,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
) -> float:
    """Exact carrier-matched direct cosine similarity between query `ev_i` and bank molecule `m` (`dm = 0` DB seed)."""
    if q_peaks <= 0 or m < 0:
        return 0.0
    q_norm = 0.0
    a_norm = 0.0
    dot = 0.0
    seen_cc = np.zeros(N_CARRIERS, np.int8)
    for j in range(q_peaks):
        sl = int(p_slot[ev_i, j])
        ad = int(s_adduct[ev_i, sl])
        if ad < 0 or ad >= len(adduct_carrier):
            continue
        cc = int(adduct_carrier[ad])
        lo = int(cc_off[m * N_CARRIERS + cc])
        hi = int(cc_off[m * N_CARRIERS + cc + 1])
        if hi <= lo:
            continue
        wq = float(p_w[ev_i, j])
        q_norm += wq * wq
        seen_cc[cc] = 1
        mz = float(p_mz[ev_i, j])
        tol = max(TOL_PPM * 1e-6 * mz, TOL_DA_MIN)
        aw, _ = _match_sorted(mz, cc_mz, cc_w, lo, hi, tol)
        if aw > 0.0:
            dot += wq * aw
    for cc in range(N_CARRIERS):
        if seen_cc[cc]:
            lo = int(cc_off[m * N_CARRIERS + cc])
            hi = int(cc_off[m * N_CARRIERS + cc + 1])
            for k in range(lo, hi):
                aw = float(cc_w[k])
                a_norm += aw * aw
    if q_norm <= 0.0 or a_norm <= 0.0:
        return 0.0
    c = dot / np.sqrt(q_norm * a_norm)
    return 1.0 if c > 1.0 else c


def build_single_synth_cc(
    cond_adduct_row: np.ndarray,
    present_row: np.ndarray,
    at_row: np.ndarray,
    ion_mz: np.ndarray,
    ion_logp: np.ndarray,
    adduct_carrier: np.ndarray,
    top_k: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack one `SynthStore` molecule's simulated conditions into a 1-molecule carrier CSR `(cc_off, cc_mz, cc_w)`."""
    cc_off = np.zeros(N_CARRIERS + 1, dtype=np.int64)
    mz_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    # Keep first present condition per carrier class
    cc_at = [-1] * N_CARRIERS
    for c_i in range(len(present_row)):
        if not present_row[c_i]:
            continue
        at = int(at_row[c_i])
        if at < 0:
            continue
        ad = int(cond_adduct_row[c_i])
        if ad < 0 or ad >= len(adduct_carrier):
            continue
        cc = int(adduct_carrier[ad])
        if cc_at[cc] < 0:
            cc_at[cc] = at
    cur = 0
    for cc in range(N_CARRIERS):
        at = cc_at[cc]
        if at >= 0:
            mz_r = np.asarray(ion_mz[at, :top_k], dtype=np.float32)
            lp_r = np.asarray(ion_logp[at, :top_k], dtype=np.float32)
            ok = (mz_r > 0.0) & np.isfinite(lp_r)
            if ok.any():
                mk = mz_r[ok]
                wk = np.exp(np.clip(lp_r[ok], -30.0, 0.0)).astype(np.float32)
                top = float(wk.max())
                if top > 0.0:
                    wk /= top
                ord_m = np.argsort(mk, kind="mergesort")
                mz_parts.append(mk[ord_m])
                w_parts.append(wk[ord_m])
                cur += len(ord_m)
        cc_off[cc + 1] = cur
    cc_mz = np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float32)
    cc_w = np.concatenate(w_parts) if w_parts else np.zeros(0, dtype=np.float32)
    return cc_off, cc_mz, cc_w


class SynthAnalogStore:
    """Memory-mapped leak-free neighbor index (`iso_nb`, `lib_nb`) for `synth_v4_clean` built by
    `scripts/aligned/build_synth_analog_index.py`."""

    def __init__(self, path: Path, expected_cohort_sha: str | None = None):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        if expected_cohort_sha is not None and self.meta.get("pack_cohort_sha256") != expected_cohort_sha:
            raise ValueError(
                f"synth_analog cohort {self.meta.get('pack_cohort_sha256')} != pack cohort {expected_cohort_sha}"
            )
        self.iso_nb = np.load(self.path / "iso_nb.npy", mmap_mode="r")
        self.iso_sim = np.load(self.path / "iso_sim.npy", mmap_mode="r")
        self.lib_nb = np.load(self.path / "lib_nb.npy", mmap_mode="r")
        self.lib_sim = np.load(self.path / "lib_sim.npy", mmap_mode="r")
        for arr in (self.iso_nb, self.iso_sim, self.lib_nb, self.lib_sim):
            try:
                os.posix_fadvise(arr._mmap.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            except Exception:
                pass


class AnalogStore:
    """Memory-mapped leak-free analog store (carrier-class peaks + clean training neighbors)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.adduct_carrier = np.load(self.path / "adduct_carrier.npy")
        self.clean_lib = np.load(self.path / "clean_lib.npy")
        self.clean_mols = np.flatnonzero(self.clean_lib).astype(np.int32)
        self.cc_off = np.load(self.path / "cc_off.npy", mmap_mode="r")
        self.cc_mz = np.load(self.path / "cc_mz.npy", mmap_mode="r")
        self.cc_w = np.load(self.path / "cc_w.npy", mmap_mode="r")
        self.train_nb = np.load(self.path / "train_nb.npy", mmap_mode="r")
        self.train_sim = np.load(self.path / "train_sim.npy", mmap_mode="r")
        self.m_mass = np.load(self.path / "m_mass.npy", mmap_mode="r")
        self.m_e180 = np.load(self.path / "m_e180.npy")
        self.m_canon_len = np.load(self.path / "m_canon_len.npy")
        # Mass-sorted clean_lib index for O(log N) near-mass hard-negative distractor sampling during training
        _cm = np.asarray(self.m_mass[self.clean_mols], np.float64)
        _ord = np.argsort(_cm, kind="mergesort")
        self.clean_mols_by_mass = self.clean_mols[_ord]
        self.clean_mass_sorted = _cm[_ord]
        for arr in (self.cc_mz, self.cc_w, self.train_nb, self.train_sim):
            try:
                os.posix_fadvise(arr._mmap.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            except Exception:
                pass
