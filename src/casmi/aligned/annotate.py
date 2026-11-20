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

from casmi.chem import ELEMENT_MASSES
from casmi.inverse.annotate import I_H, M_H, MAX_MATCHES, RDBE_WEIGHT, TOL_ABS, TOL_PPM

ALTS = 4  # alternatives kept per peak
ERR_UNIT = 1e-7  # mass errors are stored in 0.1 ppm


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
