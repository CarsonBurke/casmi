"""Acquisition-level comparisons for fixed, source-separated references.

The library and measured bags each keep their own physical scan IDs. Exclude
every row incompatible with source policy before passing it into an operation
on spectral data. All same-key and different-key hypotheses share the guard.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from casmi.retrieval import reflib_v2 as reference

COLUMNS = ("available", "entropy", "fragment", "mean_entropy", "same_adduct", "mirrors", "comparisons")


@njit(parallel=True, cache=True)
def _prepare(rows, selected, raw_off, masses, power, precursor, out_off):
    total = out_off[-1]
    full_m = np.empty(total, np.float64)
    full_p = np.empty(total, np.float64)
    frag_m = np.empty(total, np.float64)
    frag_p = np.empty(total, np.float64)
    full_end = np.full(len(rows), -1, np.int64)
    frag_end = np.full(len(rows), -1, np.int64)
    for s in prange(len(rows)):
        if not selected[s]:
            continue
        j = rows[s]
        start, end = raw_off[j], raw_off[j + 1]
        mz = masses[start:end]
        y = power[start:end]
        if np.any(mz[:-1] > mz[1:]):
            order = np.argsort(mz)
            mz, y = mz[order], y[order]
        a = out_off[s]
        fm, fp = reference._prep(mz, y, np.inf)
        b = a + len(fm)
        full_m[a:b], full_p[a:b] = fm, fp
        full_end[s] = b
        gm, gp = reference._prep(mz, y, precursor[s] - reference.FRAG_MARGIN)
        c = a + len(gm)
        frag_m[a:c], frag_p[a:c] = gm, gp
        frag_end[s] = c
    return full_end, frag_end, full_m, full_p, frag_m, frag_p


def prepare(raw, selected):
    if selected.dtype != np.bool_ or selected.shape != raw.scans.shape:
        raise ValueError("one physical selection per scan required")
    sizes = raw.offsets[raw.scans + 1] - raw.offsets[raw.scans]
    offsets = np.r_[0, np.cumsum(sizes * selected, dtype=np.int64)]
    blocks = _prepare(raw.scans, selected, raw.offsets, raw.mz, raw.power, raw.pmz, offsets)
    return (offsets, *blocks)


@njit(cache=True, inline="always")
def compare(q, qi, r, ri):
    off, ends, stops, mz, intensity, frag, frag_in = q
    roff, rend, rstop, rmz, rint, rfrag, rfrag_in = r
    a, b, c = off[qi], ends[qi], stops[qi]
    u, v, w = roff[ri], rend[ri], rstop[ri]
    if b < a or v < u or c < a or w < u:
        raise ValueError("unprepared acquisition")
    full, matched = reference._match(mz[a:b], intensity[a:b], rmz[u:v], rint[u:v])
    part, _ = reference._match(frag[a:c], frag_in[a:c], rfrag[u:w], rfrag_in[u:w])
    return full, part, matched


@njit(cache=True)
def compare_source(rows, src, adduct, negative, starts, q, held, r):
    """Aggregate best surviving independent source per query scan, never per pair."""
    lo, hi = starts[q], starts[q + 1]
    best = np.zeros(hi - lo, np.float64)
    fc = np.zeros(hi - lo, np.float64)
    gc = np.zeros(hi - lo, np.float64)
    answer = np.zeros(len(COLUMNS), np.float64)
    count = 0
    for qi in range(lo, hi):
        count += src[qi] == held
    if count == 0:
        raise ValueError("query source has no scans")
    for ri in range(starts[r], starts[r + 1]):
        if src[ri] == held:
            continue
        allowed = False
        duplicate = False
        for qi in range(lo, hi):
            if src[qi] != held or negative[qi] != negative[ri]:
                continue
            allowed = True
            full, frag, _ = compare(rows, qi, rows, ri)
            answer[6] += 1
            if max(full, frag) >= reference.MIRROR_SIM:
                duplicate = True
                break
            fc[qi - lo] = full
            gc[qi - lo] = frag
        if duplicate:
            answer[5] += 1
            continue
        if not allowed:
            continue
        answer[0] += 1
        for qi in range(lo, hi):
            if src[qi] != held or negative[qi] != negative[ri]:
                continue
            full, frag = fc[qi - lo], gc[qi - lo]
            answer[1] = max(answer[1], full)
            answer[2] = max(answer[2], frag)
            best[qi - lo] = max(best[qi - lo], full)
            if adduct[qi] == adduct[ri]:
                answer[4] = max(answer[4], full)
    answer[3] = best.sum() / count
    return answer


@njit(cache=True, parallel=True)
def source_pairs(rows, src, adduct, negative, starts, queries, held, refs):
    output = np.empty((len(queries), len(COLUMNS)))
    for p in prange(len(queries)):
        output[p] = compare_source(rows, src, adduct, negative, starts, queries[p], held[p], refs[p])
    return output
