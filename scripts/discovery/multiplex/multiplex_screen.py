"""Lossless precursor and native m/z occupancy pruning of the public copy test.

A full or fragment entropy match cannot miss any entire disjoint collection
of query centroids whose combined normalized weight exceeds 0.10. A donor
centroid is always located on a native m/z. For each collection construct
the OR of all admissible m/z buckets, then AND across collections. Hash
collisions can only add work. Shorter-list containment has a separate
unconditional +/-0.05 Da pass.
"""

from __future__ import annotations

from time import process_time

import numba as nb
import numpy as np

from casmi.isoformer.library_copy import SUBSET_PREC_TOL
from casmi.retrieval import reflib_v2 as ref
from scripts.discovery import external_prior_copy as guard
from scripts.discovery.lineage_core import _popcount

BINS = 2048
SCALE = 40.0
TILE = 64
WIDTH = TILE * 64
GROUPS = 3
ONE = np.uint64(1)
ALL = ~ONE | ONE


@nb.njit(cache=True, parallel=True)
def index(order, off, mz):
    # A tile is 4096 consecutive donors in precursor order. Each thread
    # writes complete disjoint 1 MiB tiles of the transposed bit matrix.
    n = (len(order) + WIDTH - 1) // WIDTH
    bits = np.empty((n, BINS, TILE), np.uint64)
    for t in nb.prange(n):
        block = bits[t]
        block[:, :] = 0
        for j in range(t * WIDTH, min((t + 1) * WIDTH, len(order))):
            r = order[j]
            word = (j >> 6) & (TILE - 1)
            flag = ONE << np.uint64(j & 63)
            for k in range(off[r], off[r + 1]):
                code = int(np.floor(mz[k] * SCALE)) & (BINS - 1)
                block[code, word] |= flag
    return bits


@nb.njit(cache=True)
def gates(masses, prob):
    rel = ref.TOL_PPM * 1e-6
    threshold = 2.0 * (1.0 - ref.MIRROR_SIM) + 1e-9
    counts = np.zeros(GROUPS, np.int32)
    codes = np.empty((GROUPS, BINS), np.int32)
    seen = np.full(BINS, -1, np.int32)
    group = 0
    accumulated = 0.0
    for j in np.argsort(-prob):
        mass = masses[j]
        width = max(ref.TOL_DA, rel * mass / (1.0 - rel)) + 1e-9
        bucket = int(np.floor((mass - width) * SCALE))
        while bucket <= int(np.floor((mass + width) * SCALE)):
            b = bucket & (BINS - 1)
            if seen[b] != group:
                seen[b] = group
                codes[group, counts[group]] = b
                counts[group] += 1
            bucket += 1
        accumulated += prob[j]
        if accumulated > threshold:
            group += 1
            accumulated = 0.0
            if group == GROUPS:
                break
    return group, counts, codes


@nb.njit(cache=True)
def _gate(block, controls, first, last, out, scratch):
    n, count, codes = controls
    if n == 0:
        out[first:last] = 0
        return
    out[first:last] = ALL
    for g in range(n):
        scratch[first:last] = 0
        for j in range(count[g]):
            row = block[codes[g, j]]
            for word in range(first, last):
                scratch[word] |= row[word]
        for word in range(first, last):
            out[word] &= scratch[word]


@nb.njit(cache=True)
def one(q, order, sorted_mass, bits, shifts, pmz, event, off, mz, power):
    a, b = off[q], off[q + 1]
    x, y = mz[a:b], power[a:b]
    full = ref._prep(x, y, np.inf)
    frag = ref._prep(x, y, pmz[q] - ref.FRAG_MARGIN)
    full_rule = gates(*full)
    frag_rule = gates(*frag)
    mask_a = np.empty(TILE, np.uint64)
    mask_b = np.empty(TILE, np.uint64)
    tmp = np.empty(TILE, np.uint64)
    visited = 0
    charged = 0
    core_a = np.searchsorted(sorted_mass, pmz[q] - SUBSET_PREC_TOL - 1e-9)
    core_b = np.searchsorted(sorted_mass, pmz[q] + SUBSET_PREC_TOL + 1e-9, side="right")
    for delta in shifts:
        radius = (ref.COPY_PREC if delta == 0 else ref.COPY_ADDUCT_TOL) + 1e-9
        center = pmz[q] + delta
        start = np.searchsorted(sorted_mass, center - radius)
        stop = np.searchsorted(sorted_mass, center + radius, side="right")
        visited += stop - start
        for t in range(start // WIDTH, (stop + WIDTH - 1) // WIDTH):
            low = max(0, (start - t * WIDTH) // 64)
            high = min(TILE, (stop - t * WIDTH + 63) // 64)
            _gate(bits[t], full_rule, low, high, mask_a, tmp)
            _gate(bits[t], frag_rule, low, high, mask_b, tmp)
            for word in range(low, high):
                first = t * WIDTH + word * 64
                candidates = mask_a[word] | mask_b[word]
                # Even when no entropy match is possible, all shorter-list
                # containment opportunities reach the authoritative test.
                if first < core_b and first + 64 > core_a:
                    candidates = ALL
                while candidates:
                    bit = candidates & (~candidates + ONE)
                    j = first + np.int64(_popcount(bit - ONE))
                    candidates ^= bit
                    if j < start or j >= stop:
                        continue
                    r = order[j]
                    if event[q] == event[r]:
                        continue
                    charged += 1
                    c, d = off[r], off[r + 1]
                    u, v = mz[c:d], power[c:d]
                    flag = guard.match.processed(x, u, y, v, abs(pmz[q] - pmz[r]))
                    if flag:
                        return flag, visited, charged
                    if guard._entropy(full, u, v, np.inf):
                        return 4, visited, charged
                    if guard._entropy(frag, u, v, pmz[r] - ref.FRAG_MARGIN):
                        return 8, visited, charged
    return 0, visited, charged


@nb.njit(cache=True, parallel=True)
def _read(rows, order, sorted_mass, bits, shifts, pmz, event, off, mz, power):
    hit = np.empty(len(rows), np.uint8)
    total = np.empty(len(rows), np.int64)
    tested = np.empty(len(rows), np.int64)
    for i in nb.prange(len(rows)):
        hit[i], total[i], tested[i] = one(
            rows[i], order, sorted_mass, bits, shifts, pmz, event, off, mz, power
        )
    return hit, total, tested


def screen(rows, pmz, mode, event, peaks):
    result = np.zeros(len(rows), np.uint8)
    work = []
    for sign, deltas in ((1, ref.COPY_ADDUCT_DELTAS_POS), (-1, ref.COPY_ADDUCT_DELTAS_NEG)):
        chosen = np.flatnonzero(mode[rows] == sign)
        if not len(chosen):
            continue
        ids = np.flatnonzero(mode == sign)
        ids = ids[np.argsort(pmz[ids])]
        mass = pmz[ids]
        shifts = np.r_[0.0, deltas, -deltas]
        start = process_time()
        bitmap = index(ids, peaks[0], peaks[1])
        work.append(dict(mode=sign, index_cpu_s=process_time() - start, bytes=bitmap.nbytes))
        print("Bitmap", work[-1], flush=True)
        args = (ids, mass, bitmap, shifts, pmz, event, *peaks)
        _read(rows[:0], *args)
        for part in (chosen[::32], chosen[np.arange(len(chosen)) % 32 != 0]):
            start = process_time()
            result[part], total, tested = _read(rows[part], *args)
            work.append(
                dict(
                    rows=len(part),
                    windows=int(total.sum()),
                    checked=int(tested.sum()),
                    hits=int(np.count_nonzero(result[part])),
                    cpu_s=process_time() - start,
                )
            )
            print("Band", work[-1], flush=True)
        del bitmap, args
    return result, work
