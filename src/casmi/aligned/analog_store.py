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
