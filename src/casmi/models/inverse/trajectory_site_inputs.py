"""Portable stereo-free adjacency and retained central segment descriptors.

Within each graph, directed edges are stored in adjacent pairs. The first
pairs match K1, then series-ring order, then bonds in neither release. The
first direction is u -> v at each ordered physical record. Every input
atom field and the three bond fields fit in one word. The other word
permutes outgoing directions into stars, without an atom-degree limit.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit


class Layout(NamedTuple):
    # Counts in undirected bonds. All offsets include the zero pad.
    offset: np.ndarray
    pairs: np.ndarray
    words: np.ndarray
    span: np.ndarray
    degree: int


@njit(cache=True, inline="always")
def _encode(atom, feat):
    e, deg, h, q, aromatic, rings, size, hybrid, valence = atom
    order, conj, ring = feat
    if not (
        0 <= e < 16
        and 0 <= deg <= 6
        and 0 <= h <= 7
        and -8 <= q <= 23
        and 0 <= aromatic <= 1
        and 0 <= rings <= 3
        and 0 <= size <= 9
        and 0 <= hybrid <= 4
        and 0 <= valence <= 6
        and 1 <= order <= 4
        and 0 <= conj <= 1
        and 0 <= ring <= 1
    ):
        raise ValueError("invalid native chemistry")
    word = e | (deg << 4) | (h << 7) | ((q + 8) << 10) | (aromatic << 15) | (rings << 16)
    word |= (size << 18) | (hybrid << 22) | (valence << 25)
    return word | ((order - 1) << 28) | (conj << 30) | (ring << 31)


@njit(cache=True, inline="always")
def _tags(a):
    e, degree, h, _, aromatic, rings = a[:6]
    donor = (e == 2 or e == 3 or e == 5) and h > 0
    return (
        (aromatic << 7)
        | ((degree >= 3) << 8)
        | ((rings > 1) << 9)
        | ((e == 2) << 10)
        | ((e == 3) << 11)
        | (donor << 12)
    )


@njit(cache=True)
def _central(links, head, atoms, cuts, span):
    """Two-ended BFS gives the exact surviving distance for every pair.

    The path between the two closest endpoints cannot traverse either
    bridge. Union flags over every shortest path, independent of traversal
    order. Thus a ring with multiple shortest paths has no arbitrary tie.
    """
    if len(cuts) < 2:
        return
    n = len(atoms)
    tags = np.empty(n, np.int32)
    for u in range(n):
        tags[u] = _tags(atoms[u])
    queue = np.empty(n, np.int32)
    distance = np.empty(n, np.int32)
    labels = np.empty(n, np.int32)
    for i in range(1, len(cuts)):
        distance.fill(255)
        for d in range(2):
            u = cuts[i, 2 + d]
            queue[d] = u
            distance[u] = 0
            labels[u] = tags[u]
        end = 2
        for p in range(n):
            if p >= end:
                break
            u = queue[p]
            depth = distance[u] + 1
            j = head[u]
            while j >= 0:
                v, flag = links[j, :2]
                if distance[v] >= depth:
                    if distance[v] == 255:
                        queue[end] = v
                        end += 1
                        distance[v] = depth
                        labels[v] = tags[v]
                    labels[v] |= labels[u] | flag
                j = links[j, 2]
        for k in range(i):
            a, b = cuts[k, 2:4]
            if distance[a] == distance[b]:
                raise ValueError("disconnected or invalid bridge pair")
            v = a if distance[a] < distance[b] else b
            span[i * (i - 1) // 2 + k] = distance[v] | labels[v]


@njit(cache=True)
def drawing(atoms, bonds, feat, cuts, ring, words, span):
    """Encode a single physical drawing on the exact K1 and K2 oriented order."""
    n, m = len(atoms), len(bonds)
    used = len(cuts) + len(ring)
    if not (
        1 <= n <= 128
        and used <= m <= 3 * n
        and len(words) == 2 * m
        and len(span) == len(cuts) * (len(cuts) - 1) // 2
    ):
        raise ValueError("wrong native graph extent")
    head = np.full(n, -1, np.int32)
    degree = np.zeros(n, np.int32)
    links = np.empty((2 * m, 3), np.int32)
    for j in range(m):
        ord, conj, rr = feat[j]
        tag = (conj << 13) | (rr << 14) | ((ord == 2 or ord == 3) << 15)
        for d in range(2):
            u, v = bonds[j, d], bonds[j, d ^ 1]
            if u >= n or v >= n or u == v:
                raise ValueError("invalid native bond")
            links[j * 2 + d, 0] = v
            links[j * 2 + d, 1] = tag
            links[j * 2 + d, 2] = head[u]
            head[u] = j * 2 + d
            degree[u] += 1
    _central(links, head, atoms, cuts, span)
    # Each identifier is the native directed address whose source is the
    # exposed endpoint at d=0. The reverse is always the next address.
    actual = np.empty(m, np.int32)
    seen = np.zeros(m, np.uint8)
    for j in range(used):
        row = cuts[j] if j < len(cuts) else ring[j - len(cuts)]
        u, v = row[2], row[3]
        if u >= n or v >= n:
            raise ValueError("wrong native endpoint")
        k = head[u]
        while k >= 0 and links[k, 0] != v:
            k = links[k, 2]
        if k < 0 or feat[k // 2, 0] != row[4] or seen[k // 2]:
            raise ValueError("missing or repeated physical boundary")
        seen[k // 2] = 1
        actual[j] = k
    fill = used
    for j in range(m):
        if not seen[j]:
            actual[fill] = j * 2
            fill += 1
    if fill != m:
        raise ValueError("incomplete permutation")
    first = np.empty(n, np.int32)
    cursor = np.empty(n, np.int32)
    start = limit = 0
    for u in range(n):
        first[u] = cursor[u] = start
        start += degree[u]
        limit = max(limit, degree[u])
    if limit > 127 or start != 2 * m:
        raise ValueError("outgoing adjacency overflow")
    # Low 17 bits index a star, next 10 bits are a table of outgoing
    # directions sorted by source. These meanings are independent.
    for j in range(2 * m):
        k = actual[j // 2] ^ (j & 1)
        u = links[k ^ 1, 0]
        words[j, 0] = _encode(atoms[u], feat[k // 2])
        words[j, 1] = first[u] | (degree[u] << 10)
    for j in range(2 * m):
        k = actual[j // 2] ^ (j & 1)
        u = links[k ^ 1, 0]
        words[cursor[u], 1] |= j << 17
        cursor[u] += 1
    return limit


@njit(cache=True, nogil=True)
def _many(rows, atom, bond, feat, ao, bo, cuts, c0, ring, r0, offset, pairs, words, span):
    limit = 0
    for i, draw in enumerate(rows):
        a, b = 2 * offset[i], 2 * offset[i + 1]
        deg = drawing(
            atom[ao[i] : ao[i + 1]],
            bond[bo[i] : bo[i + 1]],
            feat[bo[i] : bo[i + 1]],
            cuts[c0[draw] : c0[draw + 1]],
            ring[r0[draw] : r0[draw + 1]],
            words[a:b],
            span[pairs[i] : pairs[i + 1]],
        )
        limit = max(limit, deg)
    return limit


def prefix(length):
    total = int(length.sum(dtype=np.int64))
    if total >= 2**31:
        raise ValueError("physical context exceeds int32")
    return np.r_[np.int32(0), length.cumsum(dtype=np.int32)]


def block(bridge, two, columns, rows):
    """Consume native CPU arrays in any caller-supplied physical drawing order."""
    rows = np.asarray(rows, dtype=np.int64)
    ao, bo = columns["atom_off"], columns["bond_off"]
    deg = bridge.cut_off[rows + 1] - bridge.cut_off[rows]
    if not (
        np.all((rows > 0) & (rows < len(bridge.whole)))
        and len(ao) == len(bo) == len(rows) + 1
        and np.array_equal(np.diff(ao), bridge.whole[rows, 5])
        and len(bridge.cut_off) == len(two.ring_off) == len(bridge.whole) + 1
    ):
        raise ValueError("changed native graph axis")
    offset = prefix(np.diff(bo))
    pairs = prefix(deg * (deg - 1) // 2)
    words = np.empty((2 * offset[-1], 2), np.uint32)
    span = np.empty(pairs[-1], np.uint16)

    def readonly(x):
        v = np.asarray(x).view()
        v.setflags(write=False)
        return v

    degree = _many(
        rows,
        columns["atom"],
        columns["bond"],
        columns["bond_feat"],
        ao,
        bo,
        readonly(bridge.cuts),
        readonly(bridge.cut_off),
        readonly(two.ring),
        readonly(two.ring_off),
        offset,
        pairs,
        words,
        span,
    )
    return Layout(offset, pairs, words, span, degree)
