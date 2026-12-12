"""A peak's ion subformulas under a hypothesised neutral formula F: the `ALTS` nearest in mass, with how many fit.

`casmi.inverse.annotate` keeps the nearest subformula alone. A peak of a large formula has several within tolerance
(the nearest is often not the ion), and which of them is real is evidence the reader should weigh, so each is kept:
its element counts f (the loss is F - f), its mass error and its ion kind (protonation or the adduct's carrier,
`casmi.inverse.annotate.ion_deltas`). The search is the same: every heavy-element count vector up to F's, hydrogens
solved from the mass residual, ring-plus-double-bond equivalents at least -1, tolerance max(`TOL_PPM`, `TOL_ABS`).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.inverse.annotate import I_H, M_H, MAX_MATCHES, RDBE_WEIGHT, TOL_ABS, TOL_PPM

ALTS = 4  # alternatives kept per peak
ERR_UNIT = 1e-7  # mass errors are stored in 0.1 ppm
ISO_KINDS = 6  # ion kind (0 proton, 1 carrier) + 2 * iso_order (0 mono, 1 M+1, 2 M+2)
I_C = ELEMENT_INDEX["C"]
I_S = ELEMENT_INDEX["S"]
I_Cl = ELEMENT_INDEX["Cl"]
I_Br = ELEMENT_INDEX["Br"]
DM_13C = 1.003354835  # 13C - 12C
DM_2C13 = 2.0 * DM_13C
DM_34S = 1.9957959  # 34S - 32S
DM_37CL = 1.9970499  # 37Cl - 35Cl
DM_81BR = 1.9979535  # 81Br - 79Br
_ISO_PRIORITY = 1e3  # Da offset per iso_order so monoisotopic always outranks M+1 which outranks M+2


@njit(cache=True)
def annotate_top(formula: np.ndarray, mz: np.ndarray, deltas: np.ndarray, alt: np.ndarray, err: np.ndarray,
                 kind: np.ndarray, n: np.ndarray, tol_ppm: float = TOL_PPM, tol_abs: float = TOL_ABS) -> None:
    """For each peak `mz[q]` against neutral formula `formula` (element counts): `alt[q, a]` (uint8 element counts)
    the a-th nearest subformula's, `err[q, a]` its signed mass error in 0.1 ppm, `kind[q, a]` its ion kind, for
    a < min(n[q], ALTS); `n[q]` how many subformulas fit (capped at MAX_MATCHES). Outputs must come zeroed."""
    E = len(formula)
    A = alt.shape[1]
    heavy = np.empty(E, np.int64)
    nh = 0
    for e in range(E):
        if e != I_H and formula[e] > 0:
            heavy[nh] = e
            nh += 1
    h_max = formula[I_H]
    Q = len(mz)
    if Q == 0:
        return
    best = np.full((Q, A), np.inf)
    counts = np.zeros(nh, np.int64)
    top = mz.max() - np.nanmin(deltas) + 1.0
    while True:
        m = 0.0
        rdbe0 = 1.0
        for j in range(nh):
            m += counts[j] * ELEMENT_MASSES[heavy[j]]
            rdbe0 += counts[j] * RDBE_WEIGHT[heavy[j]]
        if m <= top:
            for q in range(Q):
                tol = max(tol_ppm * 1e-6 * mz[q], tol_abs)
                for k in range(2):
                    if np.isnan(deltas[k]):
                        continue
                    r = mz[q] - deltas[k] - m
                    h = int(np.round(r / M_H))
                    if h < 0 or h > h_max or rdbe0 - 0.5 * h < -1.0:
                        continue
                    e_abs = abs(r - h * M_H)
                    if e_abs > tol:
                        continue
                    if n[q] < MAX_MATCHES:
                        n[q] += 1
                    if e_abs >= best[q, A - 1]:
                        continue
                    a = A - 1  # insert, keeping the alternatives nearest first
                    while a > 0 and best[q, a - 1] > e_abs:
                        best[q, a] = best[q, a - 1]
                        err[q, a] = err[q, a - 1]
                        kind[q, a] = kind[q, a - 1]
                        for e in range(E):
                            alt[q, a, e] = alt[q, a - 1, e]
                        a -= 1
                    best[q, a] = e_abs
                    err[q, a] = int(np.round((r - h * M_H) / mz[q] / ERR_UNIT))
                    kind[q, a] = k
                    for e in range(E):
                        alt[q, a, e] = 0
                    for j in range(nh):
                        alt[q, a, heavy[j]] = counts[j]
                    alt[q, a, I_H] = h
        j = 0
        while j < nh and counts[j] == formula[heavy[j]]:
            counts[j] = 0
            j += 1
        if j == nh:
            break
        counts[j] += 1


@njit(cache=True, parallel=True)
def annotate_spectra(formulas: np.ndarray, deltas: np.ndarray, mz: np.ndarray, off: np.ndarray, alt: np.ndarray,
                     err: np.ndarray, kind: np.ndarray, n: np.ndarray) -> None:
    """`annotate_top` of every spectrum s (peaks mz[off[s]:off[s + 1]]) against `formulas[s]` under `deltas[s]`, in
    parallel over spectra. Outputs are per peak and must come zeroed."""
    for s in prange(len(off) - 1):
        a, b = off[s], off[s + 1]
        annotate_top(formulas[s].astype(np.int64), mz[a:b], deltas[s], alt[a:b], err[a:b], kind[a:b], n[a:b])


@njit(cache=True)
def _insert_alt(q: int, score: float, resid: float, mz_q: float, k_code: int, heavy: np.ndarray, counts: np.ndarray,
                nh: int, h: int, best: np.ndarray, alt: np.ndarray, err: np.ndarray, kind: np.ndarray,
                n: np.ndarray) -> None:
    A, E = alt.shape[1], alt.shape[2]
    if n[q] < MAX_MATCHES:
        n[q] += 1
    if score >= best[q, A - 1]:
        return
    a = A - 1
    while a > 0 and best[q, a - 1] > score:
        best[q, a] = best[q, a - 1]
        err[q, a] = err[q, a - 1]
        kind[q, a] = kind[q, a - 1]
        for e in range(E):
            alt[q, a, e] = alt[q, a - 1, e]
        a -= 1
    best[q, a] = score
    err[q, a] = int(np.round(resid / mz_q / ERR_UNIT))
    kind[q, a] = k_code
    for e in range(E):
        alt[q, a, e] = 0
    for j in range(nh):
        alt[q, a, heavy[j]] = counts[j]
    alt[q, a, I_H] = h


@njit(cache=True)
def annotate_top_iso(formula: np.ndarray, mz: np.ndarray, deltas: np.ndarray, alt: np.ndarray, err: np.ndarray,
                     kind: np.ndarray, n: np.ndarray, tol_ppm: float = TOL_PPM, tol_abs: float = TOL_ABS) -> None:
    """Non-destructive isotope-aware subformula annotation. Checks monoisotopic (iso=0), 13C M+1 (iso=1, when C>=1),
    and M+2 (iso=2: 2x13C when C>=2, 34S when S>=1, 37Cl when Cl>=1, 81Br when Br>=1). Monoisotopic matches always
    rank ahead of M+1, which rank ahead of M+2 (`kind = k + 2 * iso_order` in 0..5). Outputs must come zeroed."""
    E = len(formula)
    A = alt.shape[1]
    heavy = np.empty(E, np.int64)
    nh = 0
    j_c, j_s, j_cl, j_br = -1, -1, -1, -1
    for e in range(E):
        if e != I_H and formula[e] > 0:
            if e == I_C:
                j_c = nh
            elif e == I_S:
                j_s = nh
            elif e == I_Cl:
                j_cl = nh
            elif e == I_Br:
                j_br = nh
            heavy[nh] = e
            nh += 1
    h_max = formula[I_H]
    Q = len(mz)
    if Q == 0:
        return
    best = np.full((Q, A), np.inf)
    counts = np.zeros(nh, np.int64)
    top = mz.max() - np.nanmin(deltas) + 1.0
    m2_shifts = np.empty(4, np.float64)
    while True:
        m = 0.0
        rdbe0 = 1.0
        for j in range(nh):
            m += counts[j] * ELEMENT_MASSES[heavy[j]]
            rdbe0 += counts[j] * RDBE_WEIGHT[heavy[j]]
        if m <= top:
            has_c1 = j_c >= 0 and counts[j_c] >= 1
            nm2 = 0
            if j_c >= 0 and counts[j_c] >= 2:
                m2_shifts[nm2] = DM_2C13
                nm2 += 1
            if j_s >= 0 and counts[j_s] >= 1:
                m2_shifts[nm2] = DM_34S
                nm2 += 1
            if j_cl >= 0 and counts[j_cl] >= 1:
                m2_shifts[nm2] = DM_37CL
                nm2 += 1
            if j_br >= 0 and counts[j_br] >= 1:
                m2_shifts[nm2] = DM_81BR
                nm2 += 1
            for q in range(Q):
                mz_q = mz[q]
                tol = max(tol_ppm * 1e-6 * mz_q, tol_abs)
                for k in range(2):
                    if np.isnan(deltas[k]):
                        continue
                    r0 = mz_q - deltas[k] - m
                    # iso = 0 (monoisotopic)
                    h = int(np.round(r0 / M_H))
                    if 0 <= h <= h_max and rdbe0 - 0.5 * h >= -1.0:
                        resid = r0 - h * M_H
                        e_abs = abs(resid)
                        if e_abs <= tol:
                            _insert_alt(q, e_abs, resid, mz_q, k, heavy, counts, nh, h, best, alt, err, kind, n)
                    # iso = 1 (13C)
                    if has_c1:
                        r1 = r0 - DM_13C
                        h = int(np.round(r1 / M_H))
                        if 0 <= h <= h_max and rdbe0 - 0.5 * h >= -1.0:
                            resid = r1 - h * M_H
                            e_abs = abs(resid)
                            if e_abs <= tol:
                                _insert_alt(q, _ISO_PRIORITY + e_abs, resid, mz_q, k + 2, heavy, counts, nh, h, best, alt, err, kind, n)
                    # iso = 2 (best valid M+2 channel for this subformula)
                    if nm2 > 0:
                        best_e2 = np.inf
                        best_res2 = 0.0
                        best_h2 = -1
                        for c2 in range(nm2):
                            r2 = r0 - m2_shifts[c2]
                            h = int(np.round(r2 / M_H))
                            if 0 <= h <= h_max and rdbe0 - 0.5 * h >= -1.0:
                                resid = r2 - h * M_H
                                e_abs = abs(resid)
                                if e_abs <= tol and e_abs < best_e2:
                                    best_e2 = e_abs
                                    best_res2 = resid
                                    best_h2 = h
                        if best_h2 >= 0:
                            _insert_alt(q, 2.0 * _ISO_PRIORITY + best_e2, best_res2, mz_q, k + 4, heavy, counts, nh, best_h2, best, alt, err, kind, n)
        j = 0
        while j < nh and counts[j] == formula[heavy[j]]:
            counts[j] = 0
            j += 1
        if j == nh:
            break
        counts[j] += 1


@njit(cache=True, parallel=True)
def annotate_spectra_iso(formulas: np.ndarray, deltas: np.ndarray, mz: np.ndarray, off: np.ndarray, alt: np.ndarray,
                         err: np.ndarray, kind: np.ndarray, n: np.ndarray) -> None:
    """`annotate_top_iso` over spectra in parallel. Outputs must come zeroed."""
    for s in prange(len(off) - 1):
        a, b = off[s], off[s + 1]
        annotate_top_iso(formulas[s].astype(np.int64), mz[a:b], deltas[s], alt[a:b], err[a:b], kind[a:b], n[a:b])
