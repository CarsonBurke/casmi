"""Sparse, charge-aware peak assignment on two-boundary coordinates."""

from __future__ import annotations

import numpy as np
from numba import njit

from scripts.discovery import ion_bridge_graph as graph
from scripts.discovery import ion_bridge_match as single
from scripts.discovery.ion_two_cut import TRANSFER

BINS = single.BINS
BLOCK = 64
MAX_KEYS = single.PEAKS * 2 * (2 * TRANSFER + 1)


@njit(cache=True)
def _index(peaks, table, heads, links, metadata, keys):
    """Use one mass index per query for every offer and both witnesses.

    A product may be compatible through either the direct or complement
    witness. Prefer direct when both pass. Pure-H adducts may express
    exactly the same composition through the proton carrier at a different
    h. Suppress only if the alternative lies in this pair's valence budget.
    """
    heads.fill(-1)
    count = aliases = 0
    for p, peak in enumerate(peaks):
        if not peak[0]:
            continue
        code = int(peak[6])
        if not (0 <= code < len(table) and code == peak[6] and peak[7] == table[code, 16]):
            raise ValueError("inconsistent measured charge")
        parent = table[code]
        z = parent[16]
        delta = single._mass(parent, 0)
        tol = max(single.MIN_DA, single.RELATIVE * peak[2])
        pure = True
        for k in range(16):
            if k != 1 and parent[k]:
                pure = False
        for carrier in range(2):
            if carrier and pure and parent[1] == z:
                continue
            atom_delta = delta if carrier else z * single.H
            for h in range(-TRANSFER, TRANSFER + 1):
                product = np.float64(peak[0]) - atom_delta + z * single.ELECTRON - h * single.H
                loss = np.float64(peak[1]) - delta + atom_delta + h * single.H
                keys[count, 0], keys[count, 1], keys[count, 2] = product, loss, tol
                metadata[count, 0] = p
                metadata[count, 1] = code
                metadata[count, 2] = carrier
                metadata[count, 3] = h
                metadata[count, 4] = abs(h + parent[1] - z) if carrier and pure else 127
                for branch in range(2):
                    center = keys[count, branch]
                    for cell in range(single._bucket(center - tol), single._bucket(center + tol) + 1):
                        if aliases >= len(links):
                            raise ValueError("unsupported m/z bounds")
                        bin_id = cell & (BINS - 1)
                        links[aliases, 0] = heads[branch, bin_id]
                        links[aliases, 1] = count
                        heads[branch, bin_id] = aliases
                        aliases += 1
                count += 1


@njit(cache=True, inline="always")
def _feasible(whole, left, right, mode, adduct, carrier, h):
    for k in range(16):
        total = np.int32(whole[8 + k])
        a = np.int32(left[8 + k])
        b = np.int32(right[8 + k])
        inside = total - a - b if mode == 1 else total - a + b if mode == 3 else a - b
        transfer = adduct[k] if carrier else 0
        if k == 1:
            transfer += h if carrier else h + adduct[16]
        if inside + transfer < 0 or total - inside + adduct[k] - transfer < 0:
            return False
    return True


@njit(cache=True, inline="always")
def _valence(order):
    if not 1 <= order <= 4:
        raise ValueError("unrecognized bond type")
    return 2 if order == 4 else int(order)


@njit(cache=True)
def _emit(whole, cuts, i, j, mode, inside, outside, heads, links, metadata, keys, table, hits, n):
    a = cuts[i]
    b = cuts[j]
    budget = _valence(a[4]) + _valence(b[4])
    for branch in range(2):
        cell = single._bucket(outside if branch else inside) & (BINS - 1)
        link = heads[branch, cell]
        while link >= 0:
            rec = links[link, 1]
            link = links[link, 0]
            h = metadata[rec, 3]
            if abs(h) > budget or metadata[rec, 4] <= budget:
                continue
            direct = keys[rec, 0] - inside
            loss = keys[rec, 1] - outside
            tol = keys[rec, 2]
            if branch:
                if abs(loss) > tol or abs(direct) <= tol:
                    continue
            elif abs(direct) > tol:
                continue
            carrier = metadata[rec, 2]
            if not _feasible(whole, a, b, mode, table[metadata[rec, 1]], carrier, h):
                continue
            if n == len(hits):
                hits = single._grow(hits)
            mass_tick, loss_tick = single._code(direct), single._code(loss)
            hits[n, 0] = metadata[rec, 0]
            hits[n, 1] = h + 6 + 16 * carrier + 32 * mode
            hits[n, 2] = i
            hits[n, 3] = j
            hits[n, 4], hits[n, 5] = mass_tick & 255, (mass_tick >> 8) & 255
            hits[n, 6], hits[n, 7] = loss_tick & 255, (loss_tick >> 8) & 255
            n += 1
    return hits, n


@njit(cache=True, nogil=True)
def _match(index, values, whole, cut_off, cuts, mask, ring_off, ring, group, table, initial):
    heads = np.empty((2, BINS), np.int32)
    links = np.empty((MAX_KEYS * 2 * 6, 2), np.int32)
    metadata = np.empty((MAX_KEYS, 5), np.int16)
    keys = np.empty((MAX_KEYS, 3), np.float64)
    offsets = np.zeros(index.size + 1, np.int32)
    hits = np.empty((initial, 8), np.uint8)
    mass = np.empty(256, np.float64)
    pos = n = 0
    for owner in range(len(index)):
        _index(values[owner], table, heads, links, metadata, keys)
        for draw in index[owner]:
            if not 0 <= draw < len(whole):
                raise ValueError("invalid K1 or ring drawing")
            full = whole[draw]
            total = single._mass(full, 8)
            u, v = cut_off[draw], cut_off[draw + 1]
            local = cuts[u:v]
            if v - u > 127:
                raise ValueError("bridge index overflow")
            for x in range(len(local)):
                mass[x] = single._mass(local[x], 8)
                for y in range(x):
                    # K1 masks exclude atom zero so are either disjoint
                    # or nested. Indices name *directed* K1 hypotheses.
                    if graph._inside(mask[u + x, 0], mask[u + x, 1], local[y, 2]):
                        i, j, mode = x, y, 0
                    elif graph._inside(mask[u + y, 0], mask[u + y, 1], local[x, 2]):
                        i, j, mode = y, x, 0
                    else:
                        i, j, mode = x, y, 1
                    inside = total - mass[i] - mass[j] if mode else mass[i] - mass[j]
                    hits, n = _emit(
                        full,
                        local,
                        i,
                        j,
                        mode,
                        inside,
                        total - inside,
                        heads,
                        links,
                        metadata,
                        keys,
                        table,
                        hits,
                        n,
                    )
            start, end = ring_off[draw], ring_off[draw + 1]
            relative = ring[start:end]
            if end - start > 256:
                raise ValueError("ring index overflow")
            first = 0
            for i in range(len(relative)):
                mass[i] = single._mass(relative[i], 8)
                if group[start + i] != group[start + first]:
                    first = i
                for j in range(first, i):
                    inside = mass[i] - mass[j]
                    outside = total - inside
                    hits, n = _emit(
                        full, relative, i, j, 2, inside, outside, heads, links, metadata, keys, table, hits, n
                    )
                    hits, n = _emit(
                        full, relative, i, j, 3, outside, inside, heads, links, metadata, keys, table, hits, n
                    )
            pos += 1
            offsets[pos] = n
    return offsets, hits[:n]


def block(index, values, single_cut, ring, table, *, hint=96):
    return _match(
        index,
        values,
        single_cut.whole,
        single_cut.cut_off,
        single_cut.cuts,
        single_cut.mask,
        ring.ring_off,
        ring.ring,
        ring.group,
        table,
        index.size * hint,
    )
