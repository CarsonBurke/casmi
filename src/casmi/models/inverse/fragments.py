from __future__ import annotations

import numpy as np
from numba import njit, types
from numba.typed import List

from casmi.core.chem import ELEMENT_MASSES, MONOISOTOPIC
from casmi.core.fragments import enumerate_fragments
from casmi.core.molgraph import HEADER
from casmi.core.molstore import N_ATOM_FEAT
from casmi.models.inverse.annotate import TOL_ABS, TOL_PPM

MAX_DH = 2
N_DH = 2 * MAX_DH + 1
MAX_CUTS = 3
N_FRAGMENT_CODES = 1 + 2 * (MAX_CUTS + 1) * N_DH
N_FRAGMENT_STATS = 3
MAX_FRAGMENTS = 8192
M_H = MONOISOTOPIC["H"]
F_ELEMENT, F_HS = 0, 2


@njit(cache=True)
def _record_fragments(data, o, max_cuts):
    n = np.int64(data[o])
    m = np.int64(data[o + 1]) + 256 * np.int64(data[o + 2])
    at = o + HEADER
    bd = at + n * N_ATOM_FEAT
    bu = np.empty(m, np.int64)
    bv = np.empty(m, np.int64)
    for b in range(m):
        bu[b] = data[bd + 2 * b]
        bv[b] = data[bd + 2 * b + 1]
    k = max_cuts
    lo, hi, cuts, _, over = enumerate_fragments(n, bu, bv, k, MAX_FRAGMENTS)
    while over and k > 1:
        k -= 1
        lo, hi, cuts, _, over = enumerate_fragments(n, bu, bv, k, MAX_FRAGMENTS)
    nb = (n + 7) >> 3
    lut = np.zeros((nb, 256), np.float64)
    for b in range(nb):
        base = b << 3
        lim = min(8, n - base)
        for bit in range(lim):
            a = base + bit
            am = ELEMENT_MASSES[data[at + a * N_ATOM_FEAT + F_ELEMENT]] + data[at + a * N_ATOM_FEAT + F_HS] * M_H
            step = 1 << bit
            for mask in range(step):
                lut[b, mask | step] = lut[b, mask] + am
    F = len(lo)
    mass = np.empty(F, np.float64)
    nb_lo = min(nb, 8)
    for f in range(F):
        s = 0.0
        w = lo[f]
        for b in range(nb_lo):
            s += lut[b, int(w & np.uint64(255))]
            w >>= np.uint64(8)
        if nb > 8:
            w = hi[f]
            for b in range(8, nb):
                s += lut[b, int(w & np.uint64(255))]
                w >>= np.uint64(8)
        mass[f] = s
    order = np.argsort(mass, kind="mergesort")
    masks = np.empty((F, 2), np.uint64)
    for j in range(F):
        masks[j, 0] = lo[order[j]]
        masks[j, 1] = hi[order[j]]
    return mass[order], cuts[order].astype(np.uint8), masks


@njit(cache=True, nogil=True)
def _fragments(data, off, max_cuts):
    n_mol = len(off) - 1
    frag_off = np.zeros(n_mol + 1, np.int64)
    cap = 256 * n_mol + 1
    masses = np.empty(cap)
    cuts = np.empty(cap, np.uint8)
    masks = np.empty((cap, 2), np.uint64)
    for i in range(n_mol):
        s = frag_off[i]
        if off[i + 1] == off[i] or data[off[i]] == 0:
            frag_off[i + 1] = s
            continue
        ms, cs, ks = _record_fragments(data, off[i], max_cuts)
        e = s + len(ms)
        if e > cap:
            cap = max(2 * cap, e)
            masses = np.concatenate((masses[:s], np.empty(cap - s)))
            cuts = np.concatenate((cuts[:s], np.empty(cap - s, np.uint8)))
            grown = np.empty((cap, 2), np.uint64)
            grown[:s] = masks[:s]
            masks = grown
        masses[s:e], cuts[s:e], masks[s:e] = ms, cs, ks
        frag_off[i + 1] = e
    total = frag_off[-1]
    return frag_off, masses[:total].copy(), cuts[:total].copy(), masks[:total].copy()


def unpack_atoms(mask: np.ndarray) -> np.ndarray:
    assert mask.dtype == np.uint64 and np.little_endian
    return np.unpackbits(np.ascontiguousarray(mask).view(np.uint8), axis=-1, bitorder="little").astype(bool)


def molecule_fragments(data: np.ndarray, off: np.ndarray, max_cuts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert 1 <= max_cuts <= MAX_CUTS
    return _fragments(data, off.astype(np.int64), max_cuts)


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, nogil=True)
def match_fragments(frag_off, masses, cuts, masks, pair_mol, pair_spec, mz, n_mz, deltas, out_code, out_mask, out_stat,
                    tol_ppm=TOL_PPM, tol_abs=TOL_ABS):
    for p in range(len(pair_mol)):
        i, s = pair_mol[p], pair_spec[p]
        lo, hi = frag_off[i], frag_off[i + 1]
        if lo == hi:
            continue
        atoms = _popcount(masks[hi - 1, 0]) + _popcount(masks[hi - 1, 1])
        for q in range(n_mz[s]):
            tol = max(tol_ppm * 1e-6 * mz[s, q], tol_abs)
            best_pen, best_err, code, n = 255, np.inf, 0, 0
            u0, u1 = np.uint64(0), np.uint64(0)
            for k in range(deltas.shape[1]):
                d = deltas[s, k]
                if np.isnan(d):
                    continue
                for dh in range(-MAX_DH, MAX_DH + 1):
                    target = mz[s, q] - d - dh * M_H
                    j = lo + np.searchsorted(masses[lo:hi], target - tol)
                    while j < hi and masses[j] <= target + tol:
                        n += 1
                        pen = cuts[j] + abs(dh)
                        err = target - masses[j]
                        if pen < best_pen:
                            best_pen, best_err, u0, u1 = pen, np.inf, np.uint64(0), np.uint64(0)
                        if pen == best_pen:
                            u0 |= masks[j, 0]
                            u1 |= masks[j, 1]
                            if abs(err) < abs(best_err):
                                best_err, code = err, fragment_code(cuts[j], dh, k)
                        j += 1
            if n:
                out_code[p, q] = code
                out_mask[p, q, 0], out_mask[p, q, 1] = u0, u1
                out_stat[p, q, 0] = np.log1p(n)
                out_stat[p, q, 1] = (_popcount(u0) + _popcount(u1)) / atoms
                out_stat[p, q, 2] = best_err / tol


@njit(cache=True)
def fragment_code(cuts, dh, delta):
    return 1 + 2 * (cuts * N_DH + dh + MAX_DH) + delta


@njit(cache=True, nogil=True)
def fragment_windows(mz, n_mz, deltas, tol_ppm=TOL_PPM, tol_abs=TOL_ABS):
    windows = np.empty((*mz.shape, deltas.shape[1] * N_DH, 3), np.float64)
    tolerance = np.empty(mz.shape, np.float64)
    for s in range(len(mz)):
        for q in range(n_mz[s]):
            radius = max(tol_ppm * 1e-6 * mz[s, q], tol_abs)
            tolerance[s, q] = radius
            for ion in range(deltas.shape[1]):
                for dh in range(-MAX_DH, MAX_DH + 1):
                    target = mz[s, q] - deltas[s, ion] - dh * M_H
                    windows[s, q, ion * N_DH + dh + MAX_DH] = (target - radius, target + radius, target)
    return windows, tolerance


@njit(cache=True, nogil=True)
def match_fragment_windows(frag_off, masses, cuts, masks, pair_mol, pair_spec, n_mz, windows, tolerance,
                           out_code, out_mask, out_stat):
    for p in range(len(pair_mol)):
        i, s = pair_mol[p], pair_spec[p]
        lo, hi = frag_off[i], frag_off[i + 1]
        if lo == hi:
            continue
        lowest, highest = masses[lo], masses[hi - 1]
        atoms = _popcount(masks[hi - 1, 0]) + _popcount(masks[hi - 1, 1])
        for q in range(n_mz[s]):
            best_pen, best_err, code, n = 255, np.inf, 0, 0
            u0, u1 = np.uint64(0), np.uint64(0)
            for slot in range(windows.shape[2]):
                lower, upper, target = windows[s, q, slot]
                if not (upper >= lowest and lower <= highest):
                    continue
                ion, dh = slot // N_DH, slot % N_DH - MAX_DH
                j = lo + np.searchsorted(masses[lo:hi], lower)
                while j < hi and masses[j] <= upper:
                    n += 1
                    pen = cuts[j] + abs(dh)
                    err = target - masses[j]
                    if pen < best_pen:
                        best_pen, best_err, u0, u1 = pen, np.inf, np.uint64(0), np.uint64(0)
                    if pen == best_pen:
                        u0 |= masks[j, 0]
                        u1 |= masks[j, 1]
                        if abs(err) < abs(best_err):
                            best_err, code = err, fragment_code(cuts[j], dh, ion)
                    j += 1
            if n:
                out_code[p, q] = code
                out_mask[p, q, 0], out_mask[p, q, 1] = u0, u1
                out_stat[p, q, 0] = np.log1p(n)
                out_stat[p, q, 1] = (_popcount(u0) + _popcount(u1)) / atoms
                out_stat[p, q, 2] = best_err / tolerance[s, q]


@njit(cache=True, nogil=True)
def match_alternatives(frag_off, masses, cuts, masks, pair_mol, pair_spec, mz, n_mz, deltas,
                       out_query, out_code, out_mask, out_error, out_count,
                       tol_ppm=TOL_PPM, tol_abs=TOL_ABS):
    capacity = out_query.shape[1]
    out_query[:] = -1
    out_code[:] = 0
    out_mask[:] = 0
    out_error[:] = 0
    out_count[:] = 0
    for p in range(len(pair_mol)):
        i, s = pair_mol[p], pair_spec[p]
        lo, hi = frag_off[i], frag_off[i + 1]
        if lo == hi:
            continue
        codes = List.empty_list(types.int64)
        word0 = List.empty_list(types.uint64)
        word1 = List.empty_list(types.uint64)
        errors = List.empty_list(types.float64)
        offsets = np.zeros(n_mz[s] + 1, np.int64)
        for q in range(n_mz[s]):
            tol = max(tol_ppm * 1e-6 * mz[s, q], tol_abs)
            best = 255
            for k in range(deltas.shape[1]):
                if np.isnan(deltas[s, k]):
                    continue
                for dh in range(-MAX_DH, MAX_DH + 1):
                    target = mz[s, q] - deltas[s, k] - dh * M_H
                    j = lo + np.searchsorted(masses[lo:hi], target - tol)
                    while j < hi and masses[j] <= target + tol:
                        best = min(best, int(cuts[j]) + abs(dh))
                        j += 1
            qc = List.empty_list(types.int64)
            q0 = List.empty_list(types.uint64)
            q1 = List.empty_list(types.uint64)
            qe = List.empty_list(types.float64)
            for k in range(deltas.shape[1]):
                if np.isnan(deltas[s, k]):
                    continue
                for dh in range(-MAX_DH, MAX_DH + 1):
                    target = mz[s, q] - deltas[s, k] - dh * M_H
                    j = lo + np.searchsorted(masses[lo:hi], target - tol)
                    while j < hi and masses[j] <= target + tol:
                        if int(cuts[j]) + abs(dh) == best:
                            qc.append(fragment_code(cuts[j], dh, k))
                            q0.append(masks[j, 0])
                            q1.append(masks[j, 1])
                            qe.append((target - masses[j]) / tol)
                        j += 1
            magnitude = np.empty(len(qe))
            for t in range(len(qe)):
                magnitude[t] = abs(qe[t])
            order = np.argsort(magnitude, kind="mergesort")
            for t in order:
                codes.append(qc[t])
                word0.append(q0[t])
                word1.append(q1[t])
                errors.append(qe[t])
            offsets[q + 1] = len(codes)
            out_count[p, q] = len(qc)
        written, level = 0, 0
        while written < min(capacity, len(codes)):
            for q in range(n_mz[s]):
                if offsets[q] + level < offsets[q + 1] and written < capacity:
                    t = offsets[q] + level
                    out_query[p, written] = q
                    out_code[p, written] = codes[t]
                    out_mask[p, written, 0] = word0[t]
                    out_mask[p, written, 1] = word1[t]
                    out_error[p, written] = errors[t]
                    written += 1
            level += 1


def alternative_buffers(pairs: int, queries: int, capacity: int) -> dict[str, np.ndarray]:
    return {"query": np.full((pairs, capacity), -1, np.int16),
            "code": np.zeros((pairs, capacity), np.uint8),
            "mask": np.zeros((pairs, capacity, 2), np.uint64),
            "error": np.zeros((pairs, capacity), np.float32),
            "count": np.zeros((pairs, queries), np.int32)}


def alternatives(fragments, pair_mol, pair_spec, mz, n_mz, deltas, capacity: int) -> dict[str, np.ndarray]:
    if not 1 <= capacity <= np.iinfo(np.int16).max:
        raise ValueError("alternative capacity must fit positive int16")
    out = alternative_buffers(len(pair_mol), mz.shape[1], capacity)
    match_alternatives(*fragments, pair_mol, pair_spec, mz, n_mz, deltas,
                       out["query"], out["code"], out["mask"], out["error"], out["count"])
    return out
