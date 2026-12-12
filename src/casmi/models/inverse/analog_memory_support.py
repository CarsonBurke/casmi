"""Spectral support for whole drawings, evaluated on the same donors for every candidate."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

NAMES = (
    "memory_vote",  # expected joint fingerprint similarity under the matched-spectrum weights
    "memory_nearest",  # nearest joint fingerprint among eligible spectral references
    "memory_best_joint",  # strongest joint spectral and structural support
    "memory_best_direct",  # direct-peak channel only
    "memory_best_shift",  # conserved-loss channel only
    "memory_both",  # joint support requiring nonzero evidence from both channels
    "memory_same_carrier",  # aligned power at like adducts
    "memory_radius_two",
    "memory_radius_three",
    "memory_atom_pairs",
    "memory_torsions",
    "memory_inclusion",  # fraction of the smaller bit set covered
)
WIDTH = 1152


@njit(inline="always", cache=True)
def _count(x):
    # The idiom lowers to a vector population count in LLVM.
    x -= (x >> np.uint64(1)) & np.uint64(0x5555555555555555)
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(inline="always", cache=True)
def _bits(x, y, start, stop):
    z = 0
    for i in range(start, stop):
        z += _count(x[i] & y[i])
    return z


@njit(inline="always", cache=True)
def _groups(x, y):
    return _bits(x, y, 0, 32), _bits(x, y, 32, 96), _bits(x, y, 96, 128), _bits(x, y, 128, 144)


@njit(parallel=True, cache=True)
def _populations(words):
    counts = np.empty((len(words), 4), np.int32)
    for i in prange(len(words)):
        counts[i] = _groups(words[i], words[i])
    return counts


@njit(parallel=True, cache=True, nogil=True)
def _score(query, ids, pool, donors, dcounts, rows, evidence, values, controls):
    for u in prange(len(query)):
        i = query[u]
        d = rows[i]
        e = evidence[i]
        weight = np.zeros(len(d), np.float64)
        normalizer = 0.0
        for j in range(len(d)):
            if d[j] < 0:
                continue
            # Geometric mean of one-to-one overlap and rare-ion retrieval,
            # squared and normalized to average similarity over donors.
            weight[j] = (e[j, 0] + e[j, 1]) * e[j, 4]
            normalizer += weight[j]
        if normalizer == 0:
            continue
        for k in range(ids.shape[1]):
            if ids[u, k] < 0:
                continue
            c = pool[ids[u, k]]
            size = _groups(c, c)
            total = size[0] + size[1] + size[2] + size[3]
            out = values[i, k]
            for j in range(len(d)):
                if not weight[j]:
                    continue
                a = d[j]
                common = _groups(c, donors[a])
                mass = dcounts[a]
                neighbor = mass[0] + mass[1] + mass[2] + mass[3]
                matched = common[0] + common[1] + common[2] + common[3]
                sim = matched / max(1, total + neighbor - matched)
                w = weight[j] / normalizer
                # The coarse index smooths one side with (.5, 1, .5),
                # giving the tridiagonal overlap operator norm at most two.
                spectral = math.sqrt(0.5 * weight[j])
                out[0] += w * sim
                out[1] = max(out[1], sim)
                out[2] = max(out[2], spectral * sim)
                out[3] = max(out[3], e[j, 0] * sim)
                out[4] = max(out[4], e[j, 1] * sim)
                out[5] = max(out[5], 2 * math.sqrt(e[j, 0] * e[j, 1]) * sim)
                out[6] = max(out[6], e[j, 2] * sim)
                for g in range(4):
                    out[7 + g] += w * common[g] / max(1, size[g] + mass[g] - common[g])
                out[11] += w * matched / max(1, min(total, neighbor))
                if len(controls):
                    wrong = controls[a]
                    intersect = _bits(c, donors[wrong], 0, 144)
                    pop = dcounts[wrong]
                    population = pop[0] + pop[1] + pop[2] + pop[3]
                    out[12] += w * intersect / max(1, total + population - intersect)


def words(bits):
    """All four descriptor families use their native, unmodified packed bit order."""
    if bits.ndim != 2 or bits.shape[1] != WIDTH or bits.dtype != np.uint8 or not bits.flags.c_contiguous:
        raise ValueError("expected contiguous, catalogue-aligned packed descriptors")
    return bits.view(np.uint64)


def score_block(queries, ids, pool, donors, counts, rows, evidence, values, controls=None):
    """Write rows of the output in place. The pool is one contiguous descriptor window."""
    if controls is None:
        controls = np.empty(0, np.int32)
    if (
        rows.shape != evidence.shape[:2]
        or evidence.shape[2:] != (5,)
        or ids.shape != (len(queries), values.shape[1])
        or values.shape != (len(rows), ids.shape[1], len(NAMES) + bool(len(controls)))
        or counts.shape != (len(donors), 4)
        or np.any(queries < 0)
        or np.any(queries >= len(rows))
        or np.any(ids < -1)
        or np.any(ids >= len(pool))
        or np.any(rows[queries] < -1)
        or np.any(rows[queries] >= len(donors))
        or (
            len(controls)
            and (controls.shape != (len(donors),) or controls.min() < 0 or controls.max() >= len(donors))
        )
    ):
        raise ValueError("incompatible spectral or structure addresses")
    _score(queries, ids, words(pool), words(donors), counts, rows, evidence, values, controls)


def populations(bits):
    return _populations(words(bits))
