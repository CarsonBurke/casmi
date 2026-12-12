"""Single-bridge transitions between measured charged fragment assignments.

The bridge store's first side excludes atom zero. Mode 0 keeps U_i minus
U_j; mode 1 keeps the complement of U_i union U_j. Equivalently both are
intersections of two directed sides. A one-cut extension of that history
must retain exactly one old side when it has two boundaries, or release a
new terminal branch when it has one. Membership is checked on all 128 raw
atoms before a chemical constraint can admit the edge.

All addresses are *assignments*, not peaks. A given peak can have many.
"""

from __future__ import annotations

import numpy as np
from numba import njit

CLASSES = ("primary_primary", "primary_chain", "chain_primary", "chain_chain")
PEAKS = 96
WORDS = PEAKS * PEAKS // 64
# Integer columns of the transient slot-local event table.
PEAK, GROUP, ARM_A, ARM_B, H, SHIFT, ORDER_A, ORDER_B = range(8)


@njit(cache=True, inline="always")
def _limit(n):
    return (np.uint64(1) << np.uint64(n)) - np.uint64(1) if n < 64 else ~np.uint64(0)


@njit(cache=True, inline="always")
def _place(arm, co, cut, mask, full):
    k = co + (arm >> 1)
    lo, hi = mask[k, 0], mask[k, 1]
    h = np.int32(cut[k, 9])
    if arm & 1:
        lo ^= _limit(full[5])
        hi ^= _limit(max(0, np.int32(full[5]) - 64))
        h = np.int32(full[9]) - h
    order = np.int32(cut[k, 4])
    return lo, hi, h, 2 if order == 4 else order


@njit(cache=True, inline="always")
def _event(row, primary, heavy, scans, full, offset, cuts, mask, events, atoms, id):
    p = np.int32(row[0])
    if primary:
        a = 2 * np.int32(row[1]) + row[2]
        b = -1
        shift = np.int32(row[3] & 7) - 4
        carrier = row[3] >> 3
    else:
        a = 2 * np.int32(row[2]) + (row[1] >> 5)
        b = 2 * np.int32(row[3]) + 1
        shift = np.int32(row[1] & 15) - 6
        carrier = (row[1] >> 4) & 1
    x, y, h, oa = _place(a, offset, cuts, mask, full)
    ob = 0
    if not primary:
        u, v, q, ob = _place(b, offset, cuts, mask, full)
        x &= u
        y &= v
        # The omitted outer pieces are disjoint by construction.
        h += q - np.int32(full[9])
    events[id, PEAK] = p
    events[id, GROUP] = scans[p] * 6 + 3 * carrier + heavy
    events[id, ARM_A] = a
    events[id, ARM_B] = b
    events[id, H] = h + shift
    events[id, SHIFT] = shift
    events[id, ORDER_A] = oa
    events[id, ORDER_B] = ob
    atoms[id, 0] = x
    atoms[id, 1] = y


@njit(cache=True, inline="always")
def _single(parent, child, order, values, events, atoms):
    if events[parent, GROUP] != events[child, GROUP]:
        return False
    if values[events[parent, PEAK], 0] <= values[events[child, PEAK], 0]:
        return False
    if abs(events[parent, SHIFT] - events[child, SHIFT]) > order or events[parent, H] < events[child, H]:
        return False
    lo, hi = atoms[child, 0], atoms[child, 1]
    pl, ph = atoms[parent, 0], atoms[parent, 1]
    return (lo & ~pl) == 0 and (hi & ~ph) == 0 and (lo != pl or hi != ph)


@njit(cache=True, inline="always")
def _accept(parent, child, n1, events, occupancy, counts, out, offset):
    kind = 2 * int(parent >= n1) + int(child >= n1)
    counts[kind] += 1
    if occupancy.size:
        cell = events[parent, PEAK] * PEAKS + events[child, PEAK]
        occupancy[kind, cell >> 6] |= np.uint64(1) << np.uint64(cell & 63)
    if out.size:
        if offset >= len(out):
            raise ValueError("lineage buffer too short")
        out[offset, 0], out[offset, 1] = parent, child
    return offset + 1


@njit(cache=True)
def workspace(maximum):
    return (
        np.empty((maximum, 8), np.int32),
        np.empty((maximum, 2), np.uint64),
        np.empty(PEAKS * 6, np.int32),
        np.empty(PEAKS * 6 * 256, np.int32),
        np.empty(maximum, np.int32),
        np.empty(2 * maximum, np.int32),
    )


@njit(cache=True, nogil=True)
def edges(values, scans, full, co, cuts, mask, one, two, memory, occupancy, counts, out, offset):
    """Join by directed endpoint or scan in O(hits + incident pairs).

    Parent and child IDs index the concatenation of K1 and K2 (including
    ring slots). Ring events are intentionally outside the single-bridge
    model. Empty occupancy or out arrays disable their materialization.
    """
    first, labels1 = one
    second, labels2 = two
    n1, size = len(first), len(first) + len(second)
    events, atoms, groups, arms, next_group, next_arm = memory
    if size > len(events):
        raise ValueError("underestimated assignment capacity")
    for j in range(size):
        if j < n1:
            _event(first[j], True, labels1[j], scans, full, co, cuts, mask, events, atoms, j)
        else:
            k = j - n1
            if second[k, 1] & 64:
                continue
            _event(second[k], False, labels2[k], scans, full, co, cuts, mask, events, atoms, j)
        g = events[j, GROUP]
        if g >= len(groups) or g < 0:
            raise ValueError("invalid scan or isotope key")
        # Reset only the active keys. A dense 96-scan arm table is much
        # larger than most assignments and several scans have few hits.
        groups[g] = -1
        arms[256 * g + events[j, ARM_A]] = -1
        if j >= n1:
            arms[256 * g + events[j, ARM_B]] = -1
    for j in range(size):
        if j >= n1 and second[j - n1, 1] & 64:
            continue
        g = events[j, GROUP]
        next_group[j] = groups[g]
        groups[g] = j
        for side in range(1 + int(j >= n1)):
            a = 256 * g + events[j, ARM_A + side]
            next_arm[2 * j + side] = arms[a]
            arms[a] = 2 * j + side

    for j in range(n1):
        i = groups[events[j, GROUP]]
        while i >= 0:
            if _single(i, j, events[j, ORDER_A], values, events, atoms):
                offset = _accept(i, j, n1, events, occupancy, counts, out, offset)
            i = next_group[i]
    for j in range(n1, size):
        if second[j - n1, 1] & 64:
            continue
        for side in range(2):
            ix = arms[256 * events[j, GROUP] + events[j, ARM_A + side]]
            order = events[j, ORDER_B - side]
            while ix >= 0:
                i = ix >> 1
                if _single(i, j, order, values, events, atoms):
                    offset = _accept(i, j, n1, events, occupancy, counts, out, offset)
                ix = next_arm[ix]
    return offset


@njit(cache=True)
def compact(values):
    """Dense scan IDs without introducing any notion of scan order."""
    keys = np.empty(len(values), np.float32)
    ids = np.empty(len(values), np.int32)
    n = 0
    for i in range(len(values)):
        j = 0
        while j < n and keys[j] != values[i, 5]:
            j += 1
        if j == n:
            keys[n] = values[i, 5]
            n += 1
        ids[i] = j
    return ids
