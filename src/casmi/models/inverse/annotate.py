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


@njit(cache=True, nogil=True)
def annotate(formula: np.ndarray, mz: np.ndarray, deltas: np.ndarray, out: np.ndarray, tol_ppm: float = TOL_PPM,
             tol_abs: float = TOL_ABS) -> None:
    Q = len(mz)
    if Q == 0:
        return
    E = len(formula)
    heavy = np.empty(E, np.int64)
    hmass = np.empty(E, np.float64)
    hrdbe = np.empty(E, np.float64)
    hcap = np.empty(E, np.int64)
    nh = 0
    for e in range(E):
        if e != I_H and formula[e] > 0:
            heavy[nh] = e
            hmass[nh] = ELEMENT_MASSES[e]
            hrdbe[nh] = RDBE_WEIGHT[e]
            hcap[nh] = formula[e]
            nh += 1
    for i in range(nh):
        for j in range(i + 1, nh):
            if hmass[j] > hmass[i]:
                heavy[i], heavy[j] = heavy[j], heavy[i]
                hmass[i], hmass[j] = hmass[j], hmass[i]
                hrdbe[i], hrdbe[j] = hrdbe[j], hrdbe[i]
                hcap[i], hcap[j] = hcap[j], hcap[i]
    h_max = formula[I_H]
    order = np.argsort(mz)
    mz_s = np.empty(Q, np.float64)
    tol_s = np.empty(Q, np.float64)
    tol_max = 0.0
    for i in range(Q):
        v = mz[order[i]]
        mz_s[i] = v
        t = max(tol_ppm * 1e-6 * v, tol_abs)
        tol_s[i] = t
        if t > tol_max:
            tol_max = t
    n_del = 0
    del_v = np.empty(2, np.float64)
    del_k = np.empty(2, np.int64)
    min_del = np.inf
    max_del = -np.inf
    for k in range(2):
        d = deltas[k]
        if not np.isnan(d):
            del_v[n_del] = d
            del_k[n_del] = k
            n_del += 1
            if d < min_del:
                min_del = d
            if d > max_del:
                max_del = d
    if n_del == 0:
        return
    best = np.full(Q, np.inf)
    tol_pad = tol_max + 1e-9
    top = mz_s[Q - 1] - min_del + tol_pad
    low_m = mz_s[0] - max_del - h_max * M_H - tol_pad
    h_span = h_max * M_H + tol_pad
    counts = np.zeros(max(nh, 1), np.int64)
    m_stack = np.zeros(max(nh, 1) + 1, np.float64)
    r_stack = np.ones(max(nh, 1) + 1, np.float64)
    rem_mass = np.zeros(max(nh, 1), np.float64)
    for j in range(nh - 2, -1, -1):
        rem_mass[j] = rem_mass[j + 1] + hcap[j + 1] * hmass[j + 1]
    if nh == 0:
        m = 0.0
        rdbe0 = 1.0
        if m >= low_m and m <= top:
            for di in range(n_del):
                d = del_v[di]
                k = del_k[di]
                lo_v = m + d - tol_pad
                hi_v = m + d + h_span
                lo_i = np.searchsorted(mz_s, lo_v)
                for idx in range(lo_i, Q):
                    v = mz_s[idx]
                    if v > hi_v:
                        break
                    r = v - d - m
                    h = int(np.round(r / M_H))
                    if h < 0 or h > h_max or rdbe0 - 0.5 * h < -1.0:
                        continue
                    err = r - h * M_H
                    if abs(err) > tol_s[idx]:
                        continue
                    q = order[idx]
                    if out[q, A_MATCHES] < MAX_MATCHES:
                        out[q, A_MATCHES] += 1
                    if abs(err) < best[q]:
                        best[q] = abs(err)
                        for e in range(E):
                            out[q, e] = 0
                        out[q, I_H] = h
                        out[q, A_KIND] = k
                        out[q, A_ERR] = int(np.round(err / v * 1e7))
    else:
        depth = 0
        counts[0] = -1
        while depth >= 0:
            c = counts[depth] + 1
            if c == 0:
                need = low_m - m_stack[depth] - rem_mass[depth]
                if need > 0.0:
                    c = int(np.ceil(need / hmass[depth]))
                    if c > 0 and m_stack[depth] + (c - 1) * hmass[depth] + rem_mass[depth] >= low_m:
                        c -= 1
            if c > hcap[depth]:
                depth -= 1
                continue
            m = m_stack[depth] + c * hmass[depth]
            if m > top:
                depth -= 1
                continue
            counts[depth] = c
            rdbe0 = r_stack[depth] + c * hrdbe[depth]
            if depth + 1 < nh:
                depth += 1
                m_stack[depth] = m
                r_stack[depth] = rdbe0
                counts[depth] = -1
            elif m >= low_m:
                for di in range(n_del):
                    d = del_v[di]
                    k = del_k[di]
                    lo_v = m + d - tol_pad
                    hi_v = m + d + h_span
                    lo_i = np.searchsorted(mz_s, lo_v)
                    for idx in range(lo_i, Q):
                        v = mz_s[idx]
                        if v > hi_v:
                            break
                        r = v - d - m
                        h = int(np.round(r / M_H))
                        if h < 0 or h > h_max or rdbe0 - 0.5 * h < -1.0:
                            continue
                        err = r - h * M_H
                        if abs(err) > tol_s[idx]:
                            continue
                        q = order[idx]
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
                            out[q, A_ERR] = int(np.round(err / v * 1e7))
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
