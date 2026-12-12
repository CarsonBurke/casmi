"""One exact precursor likelihood per projected target formula in the uncurated parent inventory."""

import math
from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem
from casmi.e2s import isomers
from casmi.inverse import local_parent as law
from casmi.inverse import observed_search as search

DELTA = law.DELTA
MULTIPLIER = isomers._MIX
DELTA_HASH = (DELTA.astype(np.uint64) * MULTIPLIER).sum(1, dtype=np.uint64)
REQUIRED = np.full((len(DELTA), 2), -1, np.int32)
for _i, _counts in enumerate(DELTA):
    _indices = np.flatnonzero(_counts < 0)
    REQUIRED[_i, : len(_indices)] = _indices


@njit(cache=True, nogil=True)
def signature(formulas):
    """Unsigned additive hash, used only to shortlist exact count-vector comparisons."""
    keys = np.zeros(len(formulas), np.uint64)
    for i in range(len(formulas)):
        for j in range(formulas.shape[1]):
            keys[i] += np.uint64(formulas[i, j]) * MULTIPLIER[j]
    return keys


@njit(cache=True, nogil=True)
def eligibility(off, reps, flags, banned):
    """Count exactly the eligible physical parents without expanding the global SID list."""
    n = np.empty(len(reps), np.int32)
    for i in range(len(n)):
        v = 0
        for j in range(off[i], off[i] + reps[i]):
            v += (flags[j] & isomers.RADICAL) == 0
        n[i] = v
    for sid in banned:
        g = np.searchsorted(off, sid, side="right") - 1
        if sid < off[g] + reps[g] and not (flags[sid] & isomers.RADICAL):
            n[g] -= 1
    return n


@lru_cache(maxsize=64)
def channels(adduct):
    rows = []
    for ch in search.channels(adduct):
        ion = chem.parse_adduct(ch.adduct)
        element = chem.ELEMENT_INDEX[ch.element] if ch.required else 0
        need = math.ceil((ch.required - dict(ion.delta).get(ch.element, 0)) / ion.n_mol) if ch.required else 0
        rows.append([ion.n_mol, ion.charge, ion.delta_mass, ch.shift, np.exp(ch.log_prior), element, need])
    return np.array(rows, np.float64)


def prepare(masses, ad, pmz, vocab):
    if not len(ad) or ad.shape != pmz.shape:
        raise ValueError("empty measurement")
    banks = [channels(vocab[i]) for i in ad]
    counts = np.array([len(rows) for rows in banks])
    params = np.concatenate(banks)
    n, charge, delta, shift = params[:, :4].T
    y = np.repeat(pmz.astype(np.float64), counts)
    center = (y * np.abs(charge) + charge * chem.ELECTRON - delta) / n - shift / n
    half = np.maximum(20e-6 * center, 0.004)[:, None]
    base = center[:, None] - law.SHIFT
    lo = np.searchsorted(masses, base - half)
    hi = np.searchsorted(masses, base + half, side="right")
    return lo, hi, np.r_[0, counts.cumsum()], params


@njit(cache=True, inline="always")
def _valid(g, k, formula, element, need):
    if formula[g, 0] + DELTA[k, 0] <= 0 or formula[g, element] + DELTA[k, element] < need:
        return False
    for j in range(2):
        e = REQUIRED[k, j]
        if e >= 0 and formula[g, e] + DELTA[k, e] < 0:
            return False
    return True


@njit(cache=True, inline="always")
def _same(vectors, j, formula, g, k):
    for e in range(16):  # noqa: SIM110 - Numba cannot compile this generator
        if vectors[j, e] != formula[g, e] + DELTA[k, e]:
            return False
    return True


@njit(cache=True, nogil=True)
def collect(lo, hi, params, formula, hashed, width):
    """Address target compositions once while retaining every eligible measured channel witness."""
    capacity = (hi - lo).sum()
    bucket = 1
    while bucket < 2 * capacity:
        bucket *= 2
    slots = np.full(bucket, -1, np.int32)
    vectors = np.empty((capacity, 16), np.int16)
    first = np.empty(capacity, np.int32)
    masks = np.zeros((capacity, 2), np.uint64)
    count = np.zeros(capacity, np.int32)
    code = np.empty(capacity, np.int32)
    entry = np.empty(capacity, np.int32)
    size = used = 0
    for i in range(len(lo)):
        element = int(params[i, 5])
        need = int(params[i, 6])
        for k in range(len(DELTA)):
            for g in range(lo[i, k], hi[i, k]):
                if width[g] == 0 or not _valid(g, k, formula, element, need):
                    continue
                key = hashed[g] + DELTA_HASH[k]
                p = np.int64(key & np.uint64(bucket - 1))
                while slots[p] >= 0 and not _same(vectors, slots[p], formula, g, k):
                    p = (p + 1) & (bucket - 1)
                position = g * len(DELTA) + k
                if slots[p] < 0:
                    slots[p] = size
                    first[size] = position
                    for e in range(16):
                        vectors[size, e] = formula[g, e] + DELTA[k, e]
                    size += 1
                branch = slots[p]
                flag = np.uint64(1) << (k & 63)
                if masks[branch, k >> 6] & flag:
                    continue
                masks[branch, k >> 6] |= flag
                count[branch] += width[g]
                first[branch] = min(first[branch], position)
                code[used] = position
                entry[used] = branch
                used += 1
    return vectors[:size], first[:size], code[:used], entry[:used], count[:size], masks[:size]


@njit(cache=True, nogil=True)
def evidence(vectors, mass, pmz, ptr, params):
    """Marginalize all legal carrier alternatives. One Student-t integral per measured pair."""
    result = np.zeros(len(mass))
    for i in range(len(pmz)):
        for j, m in enumerate(mass):
            total = value = 0.0
            for k in range(ptr[i], ptr[i + 1]):
                if vectors[j, int(params[k, 5])] < params[k, 6]:
                    continue
                z = params[k, 1]
                predicted = (params[k, 0] * m + params[k, 2] - z * chem.ELECTRON) / abs(z) + params[
                    k, 3
                ] / abs(z)
                predicted = max(predicted, 1e-9)
                error = (pmz[i] - predicted) / predicted * 250000.0
                term = 1.0 + error * error
                total += params[k, 4]
                value += params[k, 4] / (term * term * math.sqrt(term))
            result[j] += math.log((3.0 / 16.0) * value / total)
    return result / len(pmz)


def route(grid, hashed, width, ad, pmz, vocab, depth, *, archive=False):
    if depth < 1 or len(width) != len(grid.mass) or len(hashed) != len(width) or len(DELTA) > 128:
        raise ValueError("invalid equation inventory")
    lo, hi, ptr, params = prepare(grid.mass, ad, pmz, vocab)
    vectors, first, code, entry, volume, masks = collect(lo, hi, params, grid.formula, hashed, width)
    mass = vectors @ chem.ELEMENT_MASSES
    score = evidence(vectors, mass, pmz.astype(np.float64), ptr, params)
    if len(score) > depth:
        edge = np.partition(score, -depth)[-depth]
        live = np.flatnonzero(score >= edge)
        if len(live) > depth:
            live = live[np.lexsort((first[live], -score[live]))[:depth]]
    else:
        live = np.arange(len(score))
    selected = live[np.argsort(first[live])]
    keep = np.full(len(score), -1, np.int32)
    keep[selected] = np.arange(len(selected), dtype=np.int32)
    inside = np.flatnonzero(keep[entry] >= 0)
    ordered = inside[np.argsort(code[inside])]
    g, shift = np.divmod(code[ordered], len(DELTA))
    branch = keep[entry[ordered]]
    if not np.isfinite(score).all():
        raise ValueError("missing parent evidence")
    shortlist = law.Routes(
        np.zeros(len(selected), np.int32), vectors[selected], score[selected], g, shift, branch, width[g]
    )
    if not archive:
        return shortlist
    return shortlist, selected, first.copy(), score.astype(np.float32), volume.copy(), masks.copy()
