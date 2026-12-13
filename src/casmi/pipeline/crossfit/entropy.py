from __future__ import annotations

import numpy as np
from numba import njit, prange

FLOOR = 0.005
TOP = 200
TOL = 0.01
LN4 = np.log(4.0)


def clean(mz: np.ndarray, intensity: np.ndarray, precursor: float) -> tuple[np.ndarray, np.ndarray]:
    mz, intensity = np.asarray(mz, np.float32), np.nan_to_num(np.asarray(intensity, np.float32))
    keep = mz <= (precursor + 2.0 if np.isfinite(precursor) else 1e9)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz) or intensity.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    top = intensity.max()
    keep = intensity >= FLOOR * top
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > TOP:
        order = np.argsort(-intensity, kind="stable")[:TOP]
        mz, intensity = mz[order], intensity[order]
    order = np.argsort(mz, kind="stable")
    return mz[order], intensity[order] / top


@njit(cache=True)
def weight(p):
    p = p / p.sum()
    h = 0.0
    for v in p:
        if v > 0:
            h -= v * np.log(v)
    if h < 3.0:
        p = p ** (0.25 + 0.25 * h)
        p = p / p.sum()
    return p


@njit(cache=True)
def similarity(m1, i1, m2, i2, tol):
    n1, n2 = len(m1), len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0
    a, b = weight(i1.astype(np.float64)), weight(i2.astype(np.float64))
    ps = np.empty(n1 * n2)
    pi = np.empty(n1 * n2, np.int64)
    pj = np.empty(n1 * n2, np.int64)
    k, start = 0, 0
    for x in range(n1):
        while start < n2 and m2[start] < m1[x] - tol:
            start += 1
        y = start
        while y < n2 and m2[y] <= m1[x] + tol:
            s = a[x] + b[y]
            ps[k] = (s * np.log(s) - a[x] * np.log(a[x]) - b[y] * np.log(b[y])) / LN4
            pi[k], pj[k] = x, y
            k += 1
            y += 1
    if k == 0:
        return 0.0
    order = np.argsort(-ps[:k])
    u1, u2 = np.zeros(n1, np.bool_), np.zeros(n2, np.bool_)
    total = 0.0
    for o in order:
        if not u1[pi[o]] and not u2[pj[o]]:
            total += ps[o]
            u1[pi[o]] = True
            u2[pj[o]] = True
    return total


@njit(parallel=True, cache=True)
def score_pairs(qs, rs, mz, intensity, off, tol):
    out = np.zeros(len(qs))
    for t in prange(len(qs)):
        q, r = qs[t], rs[t]
        out[t] = similarity(mz[off[q]:off[q + 1]], intensity[off[q]:off[q + 1]], mz[off[r]:off[r + 1]], intensity[off[r]:off[r + 1]], tol)
    return out
