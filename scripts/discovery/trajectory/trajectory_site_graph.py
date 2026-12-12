"""Diagnostic stereofree chemistry codes for oriented physical edges.

Only the equality census consumes these signatures. A trainable likelihood
would use individual chemistry channels rather than these integer codes.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def mix(key, word):
    x = np.uint64(key) ^ (np.uint64(word) + np.uint64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _add(counts, x, order, second, planar):
    el, hc, shape, ring = x[:4]
    h = hc & 7
    q = (hc >> 3) - 8
    aromatic = (shape & 8) > 0
    hyb = ring >> 4
    counts[0] += 1
    counts[1] += el == 3
    counts[2] += el == 4
    counts[3] += el == 5 or (second and el == 6)
    counts[4] += (3 <= el <= 6 and planar) if second else el == 6
    counts[5] += el == 2 or el > 6
    counts[6] += h
    counts[7] += (el == 3 or el == 4 or el == 6) and h > 0
    counts[8] += q > 0
    counts[9] += q < 0
    counts[10] += aromatic
    counts[11] += 0 if aromatic else int(hyb == 2) + 2 * int(hyb == 1)
    counts[12] += (shape >> 4) & 3
    counts[13] += max(0, (shape & 7) - 2)
    counts[14] += order if order != 3 else 0
    counts[15] += order == 3


@njit(cache=True)
def shell(sites, u, v, out):
    """Unsigned legacy counts before x/(1+x), with zero at a contracted edge."""
    out.fill(0)
    if u == v:
        return
    for e in sites[u, 4:]:
        a = (e & 63) - 1
        if a < 0 or a == v:
            continue
        _add(out[:16], sites[a], e >> 6, False, False)
        planar = (sites[a, 2] & 8) > 0 or 1 <= (sites[a, 3] >> 4) <= 2
        for f in sites[a, 4:]:
            b = (f & 63) - 1
            if b >= 0 and b != u:
                _add(out[16:], sites[b], f >> 6, True, planar)


@njit(cache=True)
def old(sites, u, v, bond, tmp):
    shell(sites, u, v, tmp)
    el, hc, shape, state = sites[u, :4]
    kind = el if el == 1 or 3 <= el <= 6 else 7 if 7 <= el <= 10 else 2
    root = kind + (hc << 3) + ((shape & 63) << 11) + (state << 18)
    root += ((shape >= 64) << 26) + (bond << 27)
    result = np.uint64(root)
    for entry in tmp.view(np.uint64):
        result = mix(result, entry)
    return result


@njit(cache=True)
def native(atoms, bonds, feat):
    """Represent each bond in both directions and retain its reverse address."""
    n = len(atoms)
    head = np.full(n, -1, np.int32)
    links = np.empty((2 * len(bonds), 4), np.int32)
    for i in range(len(bonds)):
        kind, conj, ring = feat[i]
        flags = kind | (conj << 3) | (ring << 4)
        for j in range(2):
            p = i * 2 + j
            u, v = bonds[i, j], bonds[i, 1 - j]
            links[p, 0], links[p, 1] = u, v
            links[p, 2], links[p, 3] = flags, head[u]
            head[u] = p
    return head, links


@njit(cache=True)
def refine(atoms, head, links):
    """Directed nonbacktracking refinement. A sum preserves branch permutations."""
    states = np.empty((7, len(links)), np.uint64)
    incoming = np.empty(len(atoms), np.uint64)
    root = np.zeros(len(atoms), np.uint64)
    for i in range(len(atoms)):
        for field in atoms[i]:
            root[i] = root[i] * np.uint64(64) + np.uint64(np.int64(field) + 8)
    for j in range(len(links)):
        states[0, j] = mix(root[links[j, 0]], links[j, 2])
    for level in range(1, 7):
        incoming.fill(0)
        for j in range(len(links)):
            incoming[links[j, 1]] += states[level - 1, j]
        for j in range(len(links)):
            source = links[j, 0]
            other = incoming[source] - states[level - 1, j ^ 1]
            states[level, j] = mix(states[0, j], other)
    return states


@njit(cache=True, inline="always")
def locate(head, links, u, v, order):
    j = head[u]
    while j >= 0:
        if links[j, 1] == v:
            if (links[j, 2] & 7) != order:
                raise ValueError("order mismatch on native drawing")
            return j
        j = links[j, 3]
    raise ValueError("absent physical edge")


@njit(cache=True)
def nearest(out, atoms, head, links, edge, queue, dist):
    """Reachable functional groups after cutting one bond, distance capped at six.

    Last four distances require a conjugated path. A ring can return to its
    other endpoint via the intact arc, but a broken bridge cannot.
    """
    out.fill(7)
    start, end = links[edge, :2]
    for mode in range(2):
        dist.fill(7)
        queue[0], dist[start] = start, 0
        p, q = 0, 1
        while p < q:
            u = queue[p]
            p += 1
            d = dist[u] + 1
            if d >= 7:
                break
            j = head[u]
            while j != -1:
                v, flags = links[j, 1:3]
                if (j >> 1) != (edge >> 1) and dist[v] == 7 and (not mode or flags & 8):
                    dist[v] = d
                    queue[q] = v
                    q += 1
                    el, degree, h, charge, arom, rings, _, hyb, _ = atoms[v]
                    if not mode:
                        for k, live in enumerate(
                            (
                                el == 2,
                                el == 3,
                                el == 3 and h > 0,
                                el == 2 and h > 0,
                                4 <= el <= 5,
                                charge != 0,
                                arom != 0,
                                rings >= 2,
                                degree >= 3,
                                (hyb == 2 or hyb == 1) and not arom,
                                not rings and el > 1,
                                v == end,
                            )
                        ):
                            if live and d < out[k]:
                                out[k] = d
                    else:
                        for k, live in enumerate((el == 2, el == 3, el >= 2 and h > 0, degree >= 3)):
                            if live and d < out[12 + k]:
                                out[12 + k] = d
                j = links[j, 3]


@njit(cache=True)
def separation(head, links, start, end, queue, dist):
    """Distance between retained endpoints without using either cut."""
    source = links[start, 0]
    target = links[end, 0]
    if source == target:
        return 0
    dist.fill(255)
    queue[0], dist[source] = source, 0
    p, q = 0, 1
    while p < q:
        u = queue[p]
        p += 1
        d = dist[u] + 1
        j = head[u]
        while j != -1:
            v = links[j, 1]
            if dist[v] == 255 and (j >> 1) != (start >> 1) and (j >> 1) != (end >> 1):
                if v == target:
                    return d
                dist[v] = d
                queue[q] = v
                q += 1
            j = links[j, 3]
    raise ValueError("disconnected retained route")


@njit(cache=True)
def describe(sites, atoms, head, links, cuts, states):
    """Keep endpoints aligned to the physical record, independent of native order."""
    out = np.empty((len(cuts), 2, 6), np.uint64)
    pos = np.empty(len(cuts), np.int32)
    tmp = np.empty(32, np.uint8)
    compact = np.empty(16, np.uint8)
    queue = np.empty(len(atoms), np.int32)
    dist = np.empty(len(atoms), np.uint8)
    for i in range(len(cuts)):
        cut = cuts[i]
        pos[i] = locate(head, links, cut[2], cut[3], cut[4])
        for d in range(2):
            j = pos[i] ^ d
            out[i, d, 0] = old(sites, cut[d], cut[d ^ 1], cut[4], tmp)
            out[i, d, 1] = links[j, 2]
            for t in range(3):
                out[i, d, t + 2] = states[2 + t * 2, j]
            nearest(compact, atoms, head, links, j, queue, dist)
            code = np.uint64(0)
            for number in compact:
                code = code * np.uint64(8) + np.uint64(number)
            out[i, d, 5] = mix(states[0, j], code)
    for i in range(len(cuts)):
        for k in range(6):
            a, b = out[i, 0, k], out[i, 1, k]
            out[i, 0, k] = mix(a, b)
            out[i, 1, k] = mix(b, a)
    return out, pos
