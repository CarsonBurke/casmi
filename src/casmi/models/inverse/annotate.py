"""Peak annotation by subformulas of a candidate's molecular formula.

Every candidate of one formula shares the annotation, so it costs one pass per (spectrum, formula),
not per structure, and gives the cross head (`casmi.inverse.model.CrossHead`) what each peak could be
chemically: the subformula f of the neutral formula F whose ion f + delta lies within the
tolerance of the peak, for delta the (de)protonation or the adduct's own carrier. f ranges over
every heavy-element count up to F's with hydrogens 0..H(F) and ring-plus-double-bond equivalents of
at least -1 (radical ions allowed). The best (smallest error) match is reported with the number of
matches, which says how ambiguous the peak is.

Per token, `N_ANN` int16 fields: f (N_ELEMENTS), F - f (N_ELEMENTS), matched (0/1), matches (capped
at MAX_MATCHES), ion kind (0 protonation, 1 adduct carrier, 2 the precursor itself) and the mass
error in 0.1 ppm. The precursor (`annotate_spectrum`) is annotated like a peak, so for a candidate of
another formula it carries the mass error that formula would have.
"""

from __future__ import annotations

import contextlib

import numpy as np
from numba import njit, prange

from casmi.chem import (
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
# Ring-plus-double-bond equivalents: 1 + sum(v - 2) / 2 over atoms of valence v.
_VALENCE = {"C": 4, "H": 1, "N": 3, "O": 2, "P": 3, "S": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1, "Si": 4, "B": 3, "Se": 2,
            "Na": 1, "K": 1, "As": 3}
RDBE_WEIGHT = np.array([(_VALENCE[e] - 2) / 2 for e in ELEMENTS])


def formula_counts(formulas: list[str]) -> np.ndarray:
    """(n, N_ELEMENTS) element counts of formula strings; zeros for one that does not parse or has an
    element outside ELEMENTS (its peaks then annotate as unmatched). Each distinct formula is parsed once."""
    uniq, inv = np.unique(np.asarray(formulas, dtype=object).astype(str), return_inverse=True)
    out = np.zeros((len(uniq), N_ELEMENTS), np.int16)
    for i, f in enumerate(uniq.tolist()):
        with contextlib.suppress(KeyError, ValueError):
            out[i] = formula_vector(parse_formula(f))
    return out[inv.ravel()]


def ion_deltas(charge: int, carrier_mass: float) -> np.ndarray:
    """m/z of an ion minus its neutral subformula's mass, for protonation and the adduct carrier (NaN
    for adducts without one); charge +1 or -1."""
    return np.array([charge * PROTON, carrier_mass - charge * ELECTRON if np.isfinite(carrier_mass) else np.nan])


@njit(cache=True)
def annotate(formula: np.ndarray, mz: np.ndarray, deltas: np.ndarray, out: np.ndarray, tol_ppm: float = TOL_PPM,
             tol_abs: float = TOL_ABS) -> None:
    """Writes the annotation of each peak `mz[q]` against neutral formula `formula` into `out[q]`
    (zeroed; unmatched peaks keep f = 0 and matched = 0)."""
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
    # Heaviest subformula worth trying: ion deltas can be negative (carriers that are losses, [M-CH3]-).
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
        # Next heavy-element count vector (odometer); done after the last.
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
    """A spectrum's cross-head queries against one formula into `out` (1 + len(mz), N_ANN; zeroed): its
    condition token as the precursor ion (which subformula it is, e.g. the formula minus water for
    [M-H2O+H]+, and its mass error: candidates of other formulas in the retrieval window differ by up
    to its width), then its peaks `mz`."""
    annotate(formula, np.array([precursor_mz]), deltas, out[:1])
    out[0, A_KIND] = KIND_PRECURSOR
    annotate(formula, mz, deltas, out[1:])


@njit(cache=True, parallel=True)
def annotate_keys(formulas: np.ndarray, precursor_mz: np.ndarray, mz: np.ndarray, n_mz: np.ndarray, deltas: np.ndarray,
                  key_spec: np.ndarray, key_formula: np.ndarray, out: np.ndarray) -> None:
    """`annotate_spectrum` of spectrum key_spec[k] against formula formulas[key_formula[k]] into out[k]
    (zeroed; (keys, 1 + peaks, N_ANN)), for every key in parallel. Spectrum s's peaks are mz[s, :n_mz[s]]."""
    for k in prange(len(key_spec)):
        s, f = key_spec[k], key_formula[k]
        formula = formulas[f].astype(np.int64)
        annotate(formula, precursor_mz[s : s + 1], deltas[s], out[k, :1])
        out[k, 0, A_KIND] = KIND_PRECURSOR
        annotate(formula, mz[s, : n_mz[s]], deltas[s], out[k, 1 : 1 + n_mz[s]])
