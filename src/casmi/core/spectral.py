"""Spectrum-to-spectrum similarity: weighted spectral entropy similarity (Li et al., Nat. Methods 2021)."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _entropy(p):
    s = 0.0
    for x in p:
        if x > 0:
            s -= x * np.log(x)
    return s


@njit(cache=True)
def _weighted(intensity):
    """Normalise to sum 1 and apply the entropy-dependent intensity weighting."""
    p = intensity / intensity.sum()
    s = _entropy(p)
    if s < 3.0:
        w = 0.25 + 0.25 * s
        p = p**w
        p = p / p.sum()
    return p


@njit(cache=True)
def _centroid(mz, intensity, tol_da):
    """Merge peaks closer than tol_da (keeps the more intense m/z, sums intensity). Input sorted by m/z."""
    n = len(mz)
    out_mz = np.empty(n)
    out_in = np.empty(n)
    k = 0
    for i in range(n):
        if k > 0 and mz[i] - out_mz[k - 1] < tol_da:
            if intensity[i] > out_in[k - 1]:
                out_mz[k - 1] = mz[i]
            out_in[k - 1] += intensity[i]
        else:
            out_mz[k] = mz[i]
            out_in[k] = intensity[i]
            k += 1
    return out_mz[:k], out_in[:k]


@njit(cache=True)
def entropy_similarity(mz_a, in_a, mz_b, in_b, tol_da=0.01, tol_ppm=0.0, max_mz=1e9):
    """Unweighted-match entropy similarity in [0, 1] with greedy one-to-one peak matching.

    Peaks above `max_mz` (e.g. precursor - 1.6) are dropped first. The match tolerance is
    max(tol_da, tol_ppm * mz * 1e-6).
    """
    ka = mz_a <= max_mz
    kb = mz_b <= max_mz
    ma, ia = mz_a[ka], in_a[ka].astype(np.float64)
    mb, ib = mz_b[kb], in_b[kb].astype(np.float64)
    if len(ma) == 0 or len(mb) == 0 or ia.sum() <= 0 or ib.sum() <= 0:
        return 0.0
    ma, ia = _centroid(ma, ia, tol_da * 0.5)
    mb, ib = _centroid(mb, ib, tol_da * 0.5)
    pa = _weighted(ia)
    pb = _weighted(ib)
    # Greedy matching by intensity product over candidate pairs within tolerance.
    na, nb = len(ma), len(mb)
    pairs_a = np.empty(na * 4 + 16, np.int64)
    pairs_b = np.empty(na * 4 + 16, np.int64)
    score = np.empty(na * 4 + 16)
    n = 0
    j0 = 0
    for i in range(na):
        tol = max(tol_da, tol_ppm * ma[i] * 1e-6)
        while j0 < nb and mb[j0] < ma[i] - tol:
            j0 += 1
        j = j0
        while j < nb and mb[j] <= ma[i] + tol:
            if n == len(score):
                pairs_a = np.concatenate((pairs_a, np.empty(n, np.int64)))
                pairs_b = np.concatenate((pairs_b, np.empty(n, np.int64)))
                score = np.concatenate((score, np.empty(n)))
            pairs_a[n] = i
            pairs_b[n] = j
            score[n] = pa[i] * pb[j]
            n += 1
            j += 1
    # Similarity = sum over matched pairs of [(x+y) ln(x+y) - x ln x - y ln y] / ln 4, which equals
    # 1 - (2 S(merged) - S(a) - S(b)) / ln 4 for the merged spectrum (a + b) / 2.
    order = np.argsort(-score[:n])
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    sim = 0.0
    for t in order:
        i, j = pairs_a[t], pairs_b[t]
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = True
        used_b[j] = True
        x, y = pa[i], pb[j]
        if x > 0 and y > 0:
            sim += (x + y) * np.log(x + y) - x * np.log(x) - y * np.log(y)
    return max(0.0, min(1.0, sim / np.log(4.0)))
