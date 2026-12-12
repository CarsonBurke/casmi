from __future__ import annotations

import contextlib

import numpy as np
from numba import njit, prange

from casmi.core.chem import (
    ELECTRON,
    ELEMENT_INDEX,
    ELEMENT_MASSES,
    ELEMENTS,
    MONOISOTOPIC,
    PROTON,
    formula_vector,
    parse_formula,
)

N_ELEMENTS = len(ELEMENTS)
N_ANN = 2 * N_ELEMENTS + 4
A_MATCHED, A_MATCHES, A_KIND, A_ERR = 2 * N_ELEMENTS, 2 * N_ELEMENTS + 1, 2 * N_ELEMENTS + 2, 2 * N_ELEMENTS + 3
KIND_PROTON, KIND_CARRIER, KIND_PRECURSOR = 0, 1, 2
MAX_MATCHES = 64
TOL_PPM = 20.0
TOL_ABS = 0.002
M_H = MONOISOTOPIC["H"]
I_H = ELEMENT_INDEX["H"]
_VALENCE = {"C": 4, "H": 1, "N": 3, "O": 2, "P": 3, "S": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1, "Si": 4, "B": 3, "Se": 2,
            "Na": 1, "K": 1, "As": 3}
RDBE_WEIGHT = np.array([(_VALENCE[e] - 2) / 2 for e in ELEMENTS])


def formula_counts(formulas: list[str]) -> np.ndarray:
    uniq, inv = np.unique(np.asarray(formulas, dtype=object).astype(str), return_inverse=True)
    out = np.zeros((len(uniq), N_ELEMENTS), np.int16)
    for i, f in enumerate(uniq.tolist()):
        with contextlib.suppress(KeyError, ValueError):
            out[i] = formula_vector(parse_formula(f))
    return out[inv.ravel()]


def ion_deltas(charge: int, carrier_mass: float) -> np.ndarray:
    return np.array([charge * PROTON, carrier_mass - charge * ELECTRON if np.isfinite(carrier_mass) else np.nan])


@njit(cache=True)
def annotate(formula: np.ndarray, mz: np.ndarray, deltas: np.ndarray, out: np.ndarray, tol_ppm: float = TOL_PPM,
             tol_abs: float = TOL_ABS) -> None:
    E = len(formula)
    heavy = np.empty(E, np.int64)
    nh = 0
    for e in range(E):
        if e != I_H and formula[e] > 0:
            heavy[nh] = e
            nh += 1
    h_max = formula[I_H]
    Q = len(mz)
    best = np.full(Q, np.inf)
    counts = np.zeros(nh, np.int64)
    top = mz.max() - np.nanmin(deltas) + 1.0 if Q else 0.0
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
                    err = r - h * M_H
                    if abs(err) > tol:
                        continue
                    if out[q, A_MATCHES] < MAX_MATCHES:
                        out[q, A_MATCHES] += 1
                    if abs(err) < best[q]:
                        best[q] = abs(err)
                        for e in range(E):
                            out[q, e] = 0
                        for j in range(nh):
                            out[q, heavy[j]] = counts[j]
                        out[q, I_H] = h
                        out[q, A_KIND] = k
                        out[q, A_ERR] = int(np.round(err / mz[q] * 1e7))
        j = 0
        while j < nh and counts[j] == formula[heavy[j]]:
            counts[j] = 0
            j += 1
        if j == nh:
            break
        counts[j] += 1
    for q in range(Q):
        if out[q, A_MATCHES] > 0:
            out[q, A_MATCHED] = 1
            for e in range(E):
                out[q, N_ELEMENTS + e] = formula[e] - out[q, e]


def annotate_spectrum(formula: np.ndarray, precursor_mz: float, mz: np.ndarray, deltas: np.ndarray, out: np.ndarray) -> None:
    annotate(formula, np.array([precursor_mz]), deltas, out[:1])
    out[0, A_KIND] = KIND_PRECURSOR
    annotate(formula, mz, deltas, out[1:])


@njit(cache=True, parallel=True)
def annotate_keys(formulas: np.ndarray, precursor_mz: np.ndarray, mz: np.ndarray, n_mz: np.ndarray, deltas: np.ndarray,
                  key_spec: np.ndarray, key_formula: np.ndarray, out: np.ndarray) -> None:
    for k in prange(len(key_spec)):
        s, f = key_spec[k], key_formula[k]
        formula = formulas[f].astype(np.int64)
        annotate(formula, precursor_mz[s : s + 1], deltas[s], out[k, :1])
        out[k, 0, A_KIND] = KIND_PRECURSOR
        annotate(formula, mz[s, : n_mz[s]], deltas[s], out[k, 1 : 1 + n_mz[s]])
