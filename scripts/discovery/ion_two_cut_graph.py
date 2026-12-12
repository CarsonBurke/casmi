"""Linear ring coordinates for every connected two-boundary fragment.

Two non-bridges form a cut iff they are traversed by the same fundamental
cycles. A class of s such bonds cuts the graph into a cycle of s blocks.
Remove the lowest-id bond in a class. The other s-1 bonds are now bridges,
and their components on the same side of the removed bond are nested. This
supplies every one of the s(s-1) directed products with s prefix rows.

For an existing MolStore entry we consume s-1 source masks, indexed by the
same lexicographic boundary ordering as fragments.enumerate_fragments.
Only a missing entry needs native graph floods. Every pair of bridges uses
the signed K1 inventory and is handled directly by ion_two_cut_match.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi import fragments
from casmi.fragments import ONE
from scripts.discovery import ion_bridge_graph as k1
from scripts.discovery import rel_sites


@njit(cache=True)
def _labels(n, edges):
    """Exact fundamental-cycle membership. Each back edge owns a distinct bit."""
    m = len(edges)
    if not 1 <= n <= 128 or m < n - 1 or m > 256:
        raise ValueError("unsupported physical ring topology")
    head = np.full(n, -1, np.int32)
    link = np.empty(2 * m, np.int32)
    for j in range(m):
        u, v = edges[j, 0], edges[j, 1]
        if not (u < n and v < n and u != v):
            raise ValueError("invalid physical endpoints")
        link[2 * j] = head[u]
        head[u] = 2 * j
        link[2 * j + 1] = head[v]
        head[v] = 2 * j + 1
    # A spanning tree and the opposite endpoint for each of its bonds.
    up = np.full(n, -1, np.int32)
    up[0] = -2
    parent = np.empty(n, np.int32)
    tree = np.zeros(m, np.bool_)
    queue = np.empty(n, np.int32)
    queue[0] = 0
    count = 1
    for pos in range(n):
        if pos >= count:
            raise ValueError("connected precursor expected")
        u = queue[pos]
        i = head[u]
        while i >= 0:
            j = i >> 1
            v = edges[j, 1 - (i & 1)]
            if up[v] == -1:
                parent[v] = u
                tree[j] = True
                up[v] = j
                queue[count] = v
                count += 1
            i = link[i]
    words = (m - n + 64) // 64
    labels = np.zeros((m, words), np.uint64)
    accum = np.zeros((n, words), np.uint64)
    t = 0
    for j in range(m):
        if not tree[j]:
            value = ONE << np.uint64(t & 63)
            col = t >> 6
            labels[j, col] = value
            accum[edges[j, 0], col] ^= value
            accum[edges[j, 1], col] ^= value
            t += 1
    for pos in range(n - 1, 0, -1):
        u = queue[pos]
        for col in range(words):
            labels[up[u], col] = accum[u, col]
            accum[parent[u], col] ^= accum[u, col]
    return labels


@njit(cache=True, inline="always")
def _same(labels, i, j):
    for c in range(labels.shape[1]):  # noqa: SIM110 - Numba cannot close over a generator
        if labels[i, c] != labels[j, c]:
            return False
    return True


@njit(cache=True, inline="always")
def _flip(adj, edges, j):
    a, b = edges[j]
    adj[a, b >> 6] ^= ONE << np.uint64(b & 63)
    adj[b, a >> 6] ^= ONE << np.uint64(a & 63)


@njit(cache=True, inline="always")
def _row(row, edges, feat, mapping, j, forward):
    u, v = edges[j, 0], edges[j, 1]
    if not forward:
        u, v = v, u
    row[0] = mapping[u] if len(mapping) else u
    row[1] = mapping[v] if len(mapping) else v
    row[2], row[3] = u, v
    row[4] = feat[j, 0]
    row[6] = 128


@njit(cache=True)
def _ring(atoms, edges, feat, cached, lo, hi, n_bridges, result, group):
    """Populate the coordinates of one physical molecule."""
    n, m = len(atoms), len(edges)
    labels = _labels(n, edges)
    bridges = 0
    for i in range(m):
        ring = False
        for w in range(labels.shape[1]):
            ring |= labels[i, w] != 0
        if ring != bool(feat[i, 2]) or not 1 <= feat[i, 0] <= 4:
            raise ValueError("ring or order inconsistent with physical graph")
        bridges += not ring
    if bridges != n_bridges:
        raise ValueError("different signed bridge count")
    # Recover exactly the same local attachment slots as K1.
    mapping = np.empty(0, np.int32)
    if n > rel_sites.SITES:
        _, mapping = rel_sites._quotient(atoms, edges, rel_sites.SITES)
    assigned = np.zeros(m, np.bool_)
    adj = np.empty((0, 2), np.uint64)
    if not cached:
        adj = fragments._adjacency(n, edges[:, 0], edges[:, 1])
    rows = classes = ptr = ring_count = 0
    scratch = np.empty(24, np.uint8)
    for i in range(m):
        anchor = rows
        for j in range(i + 1, m):
            if not _same(labels, i, j):
                continue
            if not feat[i, 2]:
                # The cached K2 suffix contributes one central bridge
                # fragment for each such pair. K1 already addresses it.
                ptr += 1
                continue
            ring_count += 2
            if not assigned[i]:
                if rows == anchor:
                    # Empty coordinate: the retained endpoint for arcs
                    # starting here is v, the first raw endpoint of i.
                    _row(result[rows], edges, feat, mapping, i, False)
                    group[rows] = classes
                    rows += 1
                    if not cached:
                        _flip(adj, edges, i)
                assigned[j] = True
                a = edges[i, 0]
                if cached:
                    if ptr + 1 >= len(lo) or (n > 64 and ptr + 1 >= len(hi)):
                        raise ValueError("short K2 cache prefix")
                    x = lo[ptr]
                    y = hi[ptr] if n > 64 else np.uint64(0)
                    if (x ^ lo[ptr + 1]) != k1._full(n) or (n > 64 and (y ^ hi[ptr + 1]) != k1._full(n - 64)):
                        raise ValueError("bad cached ring partition")
                else:
                    _flip(adj, edges, j)
                    x, y = fragments._flood(adj, a)
                    _flip(adj, edges, j)
                inside = k1._inside(x, y, edges[j, 0])
                if (
                    not k1._inside(x, y, a)
                    or k1._inside(x, y, edges[i, 1])
                    or inside == k1._inside(x, y, edges[j, 1])
                ):
                    raise ValueError("paired cut endpoint does not match prefix")
                scratch.fill(0)
                _row(scratch, edges, feat, mapping, j, bool(inside))
                charge = k1._add_word(x, atoms, 0, scratch) + k1._add_word(y, atoms, 64, scratch)
                if not -128 <= charge < 128:
                    raise ValueError("unrepresentable ring charge")
                scratch[6] = 128 + charge
                # Strict nesting implies order by size is the path order.
                place = rows
                while place > anchor and result[place - 1, 5] > scratch[5]:
                    for k in range(24):
                        result[place, k] = result[place - 1, k]
                    place -= 1
                if place == anchor or result[place - 1, 5] == scratch[5]:
                    raise ValueError("ambiguous prefix ordering")
                for k in range(24):
                    result[place, k] = scratch[k]
                group[rows] = classes
                rows += 1
            ptr += 2
        if rows > anchor:
            if not cached:
                _flip(adj, edges, i)
            classes += 1
    if cached and ptr > len(lo):
        raise ValueError("incomplete K2 suffix")
    return rows, ring_count


@njit(cache=True, nogil=True)
def block(atom_off, atoms, bond_off, bonds, feat, draw, slots, whole, cut_off, row, prefix, low, high):
    """Gather given physical graph addresses and corresponding signed K1 slots.

    row is the role-local mapping to packed K2 cache entries, -1 for
    uncovered molecules. prefix excludes the whole and K1 pivots.
    """
    cap = 0
    for i in draw:
        if not 0 <= i < len(bond_off) - 1:
            raise ValueError("invalid source row")
        cap += bond_off[i + 1] - bond_off[i]
    offsets = np.zeros(len(draw) + 1, np.int32)
    result = np.zeros((cap, 24), np.uint8)
    groups = np.empty(cap, np.uint8)
    exposure = np.zeros((len(draw), 2), np.int32)
    count = 0
    for pos in range(len(draw)):
        s, d = slots[pos], draw[pos]
        a, b = atom_off[d], atom_off[d + 1]
        u, v = bond_off[d], bond_off[d + 1]
        k = cut_off[s + 1] - cut_off[s]
        if not (
            0 < s < len(whole)
            and 0 <= a < b <= len(atoms)
            and b - a == whole[s, 5]
            and 0 <= u <= v <= len(bonds)
            and v <= len(feat)
        ):
            raise ValueError("physical graph dimensions do not match K1")
        if whole[s, 0] or v - u == k:
            # K1 excludes disconnected salts. A tree has no ring state.
            offsets[pos + 1] = count
            if not whole[s, 0]:
                exposure[pos, 0] = k * (k - 1) // 2
            continue
        f = row[s]
        first = prefix[f] if f >= 0 else 0
        last = prefix[f + 1] if f >= 0 else 0
        if not 0 <= first <= last <= len(low):
            raise ValueError("invalid K2 source prefix")
        n, directed = _ring(
            atoms[a:b],
            bonds[u:v],
            feat[u:v],
            f >= 0,
            low[first:last],
            high[first:last] if b - a > 64 else high[:0],
            k,
            result[count:],
            groups[count:],
        )
        count += n
        offsets[pos + 1] = count
        exposure[pos, 0] = k * (k - 1) // 2
        exposure[pos, 1] = directed
    return offsets, result[:count], groups[:count], exposure
