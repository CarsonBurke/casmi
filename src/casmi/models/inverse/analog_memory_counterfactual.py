"""Share all carrier-corrected hypothetical bridge masses across local products.

Each parent bridge has two ordinary descendants, depending on the location
of an edit with a fixed formula displacement. They are alternatives, not two
observations. A hydrogen-changing bond-order edit has one exceptional split.
Closing a ring removes every bridge on the cycle. Opening a ring may expose
additional bridges that have no parent counterpart and are outside this assay.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from casmi.inverse import analog_memory_anchors as measured
from casmi.inverse import local_transduction as law

NAMES = ("coverage", "coverage_max", "site", "site_max", "reversed", "specific", "count")
PEAKS = measured.PEAKS
F = len(NAMES)


class Tables(NamedTuple):
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    original: np.ndarray
    variant: np.ndarray


@njit(cache=True)
def _sides(index, new, whole, off, cuts):
    """One slot per orientation. u unchanged, u shifted, or ΔH split."""
    n = len(index)
    cap = 0
    for x in index:
        cap += 3 * (off[x + 1] - off[x])
    output = np.zeros((3 * n + 1, 24), np.uint8)
    start = np.zeros(3 * n + 2, np.int32)
    emitted = np.empty((cap, 24), np.uint8)
    original = np.empty(cap, np.int32)
    family = np.zeros(3 * n + 1, np.int8)
    count = 0
    slot = 0
    delta = np.empty(16, np.int32)
    for i in range(n):
        x = index[i]
        dh = np.int32(new[i, 1]) - np.int32(whole[x, 9])
        half = abs(dh) == 2
        for e in range(16):
            delta[e] = np.int32(new[i, e]) - np.int32(whole[x, 8 + e])
            half = half and (e == 1 or delta[e] == 0)
        for v in range(3):
            slot += 1
            family[slot] = v
            output[slot] = whole[x]
            output[slot, 8:] = new[i]
            if v != 2 or half:
                for j in range(off[x], off[x + 1]):
                    bond = cuts[j, 4]
                    if v == 2 and bond != (2 if dh > 0 else 1):
                        continue
                    emitted[count] = cuts[j]
                    if v == 2:
                        emitted[count, 4] = bond - (dh // 2)
                    valid = True
                    left = right = 0
                    for e in range(16):
                        change = 0 if v == 0 else (delta[e] if v == 1 else delta[e] // 2)
                        a = np.int32(cuts[j, 8 + e]) + change
                        b = np.int32(new[i, e]) - a
                        if a < 0 or b < 0:
                            valid = False
                            break
                        if e != 1:
                            left += a
                            right += b
                        emitted[count, 8 + e] = a
                    if not valid or not left or not right:
                        continue
                    original[count] = j
                    count += 1
            start[slot + 1] = count
    return output, start, emitted[:count], original[:count], family


def sides(index, formula, parent):
    if (
        index.ndim != 1
        or index.dtype.kind != "i"
        or not len(index)
        or index.min() < 1
        or index.max() >= len(parent.whole)
        or formula.shape != (len(index), 16)
        or formula.dtype.kind not in "iu"
        or (formula < 0).any()
        or (formula > 255).any()
        or parent.cut_off.shape != (len(parent.whole) + 1,)
        or parent.cut_off[-1] != len(parent.cuts)
        or np.diff(parent.cut_off).max() >= 128
    ):
        raise ValueError("incorrect physical equation support")
    return Tables(*_sides(index, formula, parent.whole, parent.cut_off, parent.cuts))


@njit(cache=True, inline="always")
def inside(mask, i):
    return bool(mask[i // 64] & (np.uint64(1) << np.uint64(i % 64)))


@njit(cache=True, inline="always")
def branch(mask, cut, move):
    """0 or 1 selects one side, 2 a split, 3 both descendants, -1 a vanished bridge."""
    rule, u, v = move[0], move[1], move[2]
    op = law.RULES[rule, 0]
    a = inside(mask, u)
    if op == law.ADD or op == law.REPLACE or op == law.CONTRACT:
        return int(a)
    if op == law.DROP:
        if cut[2] == u or cut[3] == u:
            return -1
        return int(a)
    b = inside(mask, v)
    if a == b:
        return int(a)
    if op == law.INSERT:
        return 3
    if op == law.REDUCE or op == law.OXIDIZE:
        return 2
    # Closure eliminates the bridge. A cycle edge cannot itself span
    # an old bridge, so an OPEN with split endpoints is inconsistent.
    return -1


@njit(cache=True, inline="always")
def addresses(taken, variant):
    if taken < 0:
        return False, False
    if taken == 3:
        return variant < 2, variant < 2
    if taken == 2:
        return variant == 2, variant == 2
    return variant == taken, variant == 1 - taken


@njit(cache=True)
def _project(
    at, width, query, channels, slots, hit_off, hits, tables, cuts, masks, moves, off, products, out
):
    n = len(products)
    if not n:
        return
    first = off[products[0]]
    count = off[products[-1] + 1] - first
    peak = np.zeros((count, PEAKS), np.float32)
    control = np.zeros_like(peak)
    w = np.zeros(PEAKS, np.float64)
    row = slots[0] // width
    total = 0.0
    eligible = 0
    for p in range(PEAKS):
        v = query[row, p]
        if v[0] and v[1] > measured.ref.FRAG_MARGIN and v[3] > 0:
            w[p] = math.sqrt(v[3])
            total += w[p]
            eligible += 1
    if not total:
        return
    for flat in slots:
        q = flat // width
        j = at[q, flat % width]
        orientation = tables.variant[j]
        for h in range(hit_off[flat], hit_off[flat + 1]):
            hit = hits[h]
            p = hit[0]
            if not w[p] or not (channels[q, p] & 15):
                continue
            target = tables.original[tables.cut_off[j] + hit[1]]
            v = query[q, p]
            reliability = measured._calibrated(hit, v[0], v[2])
            for i in range(count):
                taken = branch(masks[target], cuts[target], moves[first + i])
                valid, reversed_side = addresses(taken, orientation)
                if valid:
                    peak[i, p] = max(peak[i, p], reliability)
                if reversed_side:
                    control[i, p] = max(control[i, p], reliability)
    probability = np.zeros(PEAKS, np.float64)
    for g in products:
        a, b = off[g] - first, off[g + 1] - first
        for i in range(a, b):
            for p in range(PEAKS):
                probability[p] += peak[i, p] / ((b - a) * n)
    avg = best = rev = 0.0
    for g in products:
        a, b = off[g] - first, off[g + 1] - first
        m = r = spec = portion = strong = 0.0
        for i in range(a, b):
            value = 0.0
            for p in range(PEAKS):
                value += peak[i, p] * w[p]
                r += control[i, p] * w[p]
                spec += peak[i, p] * w[p] * (1.0 - probability[p])
                portion += peak[i, p] > 0
            m += value
            strong = max(strong, value)
        out[g, 0] = m / (total * (b - a))
        out[g, 1] = strong / total
        out[g, 4] = r / (total * (b - a))
        out[g, 5] = spec / (total * (b - a))
        out[g, 6] = portion / (eligible * (b - a))
        avg += out[g, 0]
        best += out[g, 1]
        rev += out[g, 4]
    for g in products:
        out[g, 2] = out[g, 0] - avg / n
        out[g, 3] = out[g, 1] - best / n
        out[g, 4] -= rev / n


@njit(cache=True, parallel=True, nogil=True)
def values(index, query, channels, inverse, hit_off, hits, tables, cuts, masks, moves, off, product_off):
    out = np.zeros((len(off) - 1, F), np.float32)
    for i in prange(len(inverse)):
        if product_off[i] == product_off[i + 1]:
            continue
        products = np.arange(product_off[i], product_off[i + 1])
        _project(
            index,
            index.shape[1],
            query,
            channels,
            inverse[i],
            hit_off,
            hits,
            tables,
            cuts,
            masks,
            moves,
            off,
            products,
            out,
        )
    return out
