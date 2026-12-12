"""Exact oriented K3 components from physical masks or missing cut-space coordinates."""

import numpy as np
from numba import njit

from casmi.fragments import DEBRUIJN, DEBRUIJN_INDEX, ONE
from scripts.discovery import atom_three_plan as plan
from scripts.discovery.ion_bridge_graph import _inside

MASSES = plan.build.MASSES


@njit(cache=True, inline="always")
def _bit(x):
    return DEBRUIJN_INDEX[((x & (~x + ONE)) * DEBRUIJN) >> np.uint64(58)]


@njit(cache=True, inline="always")
def _label_zero(labels, i):
    for w in range(labels.shape[1]):  # noqa: SIM110
        if labels[i, w]:
            return False
    return True


@njit(cache=True, inline="always")
def _path(a, b, c, lost):
    if (a & 255) > (b & 255):
        a, b = b, a
    if (b & 255) > (c & 255):
        b, c = c, b
    if (a & 255) > (b & 255):
        a, b = b, a
    return (lost << 27) | (c << 18) | (b << 9) | a


@njit(cache=True)
def _project(low, high, n, edges, labels, weight, path, mass):
    # XOR incident sets over the cached atom mask cancels all internal bonds.
    incidence = np.zeros((n, 4), np.uint64)
    bridge = np.empty(len(edges), np.int32)
    for i in range(len(edges)):
        bridge[i] = _label_zero(labels, i)
        for z in range(2):
            incidence[edges[i, z], i >> 6] |= ONE << np.uint64(i & 63)
    for t in range(len(low)):
        lo, hi = low[t], high[t] if n > 64 else np.uint64(0)
        a = b = c = d = np.uint64(0)
        z = 0.0
        for word in range(1 + (n > 64)):
            x = hi if word else lo
            while x:
                r = _bit(x) + 64 * word
                if r >= n:
                    raise ValueError("extra atom in fragment")
                z += weight[r]
                a ^= incidence[r, 0]
                if len(edges) > 64:
                    b ^= incidence[r, 1]
                    c ^= incidence[r, 2]
                    d ^= incidence[r, 3]
                x &= x - ONE
        value = nb = p = 0
        for word, bits in enumerate((a, b, c, d)):
            while bits:
                e = _bit(bits) + 64 * word
                side = int(_inside(lo, hi, edges[e, 1]))
                value |= (e | (side << 8)) << (9 * p)
                nb += bridge[e]
                bits &= bits - ONE
                p += 1
        if p != 3 or nb == 2:
            raise ValueError("mask does not define K3 in native atom order")
        path[t] = value | (min(3, 1 + nb) << 27)
        mass[t] = z


@njit(cache=True)
def _tree(n, edges):
    # A tree coordinate per bond. XOR for a cut gives the side excluding atom zero.
    head = np.full(n, -1, np.int32)
    link = np.empty(2 * len(edges), np.int32)
    for j in range(len(link)):
        u = edges[j >> 1, j & 1]
        link[j] = head[u]
        head[u] = j
    up = np.full(n, -1, np.int32)
    q = np.zeros(n, np.int32)
    up[0] = -2
    size = 1
    for i in range(n):
        j = head[q[i]]
        while j >= 0:
            v = edges[j >> 1, 1 - (j & 1)]
            if up[v] == -1:
                up[v] = j
                q[size] = v
                size += 1
            j = link[j]
    masks = np.zeros((len(edges), 2), np.uint64)
    for i in range(n - 1, 0, -1):
        v = q[i]
        j = up[v]
        masks[j >> 1, v >> 6] |= ONE << np.uint64(v & 63)
        parent = up[edges[j >> 1, j & 1]]
        if parent >= 0:
            masks[parent >> 1, 0] ^= masks[j >> 1, 0]
            masks[parent >> 1, 1] ^= masks[j >> 1, 1]
    return masks


@njit(cache=True, inline="always")
def _in(tree, i, v):
    return int(_inside(tree[i, 0], tree[i, 1], v))


@njit(cache=True)
def _write(path, mass, seen, p, w, lo, hi, weight, flip):
    if len(seen):
        z = np.searchsorted(seen, w)
        if z < len(seen) and seen[z] == w:
            return p
    if p >= len(path):
        raise ValueError("too many K3 components")
    z = 0.0
    for col, x in enumerate((lo, hi)):
        if flip:
            x = ~x
            if len(weight) <= 64 * col:
                x = np.uint64(0)
            elif len(weight) < 64 * (col + 1):
                x &= (ONE << np.uint64(len(weight) - 64 * col)) - ONE
        while x:
            z += weight[_bit(x) + 64 * col]
            x &= x - ONE
    path[p] = w
    mass[p] = z
    return p + 1


@njit(cache=True)
def _missing(n, edges, labels, weight, path, mass, start):
    tree = _tree(n, edges)
    bridge = np.empty(len(edges), np.int32)
    ring = np.empty(len(edges), np.int32)
    nb = nr = 0
    for i in range(len(edges)):
        if _label_zero(labels, i):
            bridge[nb] = i
            nb += 1
        else:
            ring[nr] = i
            nr += 1
    p = start
    seen = np.sort(path[:start])
    for a in range(nb):
        i = bridge[a]
        for b in range(a):
            j = bridge[b]
            x = _in(tree, i, edges[j, 0])
            y = _in(tree, j, edges[i, 0])
            for c in range(b):
                k = bridge[c]
                z = _in(tree, k, edges[i, 0])
                if (
                    x != _in(tree, i, edges[k, 0])
                    or y != _in(tree, j, edges[k, 0])
                    or z != _in(tree, k, edges[j, 0])
                ):
                    continue
                # The central fragment is the intersection of the three inner half-trees.
                lo = tree[i, 0] ^ tree[j, 0] ^ tree[k, 0]
                hi = tree[i, 1] ^ tree[j, 1] ^ tree[k, 1]
                flip = int(_inside(lo, hi, edges[i, 0])) != (_in(tree, i, edges[i, 0]) == x)
                u = i | ((_in(tree, i, edges[i, 1]) == x) << 8)
                v = j | ((_in(tree, j, edges[j, 1]) == y) << 8)
                w = k | ((_in(tree, k, edges[k, 1]) == z) << 8)
                p = _write(path, mass, seen, p, _path(u, v, w, 3), lo, hi, weight, flip)
    for a in range(nr):
        i = ring[a]
        for b in range(a):
            j = ring[b]
            cyclic = not plan.cycle._same(labels, i, j)
            for c in range(b if cyclic else nb):
                k = ring[c] if cyclic else bridge[c]
                if cyclic and not plan.triple(labels, i, j, k):
                    continue
                lo = tree[i, 0] ^ tree[j, 0] ^ tree[k, 0]
                hi = tree[i, 1] ^ tree[j, 1] ^ tree[k, 1]
                flip = (
                    False
                    if cyclic
                    else int(_inside(lo, hi, edges[k, 0]))
                    != (_in(tree, k, edges[k, 0]) == _in(tree, k, edges[i, 0]))
                )
                for _t in range(1 + cyclic):
                    u = i | ((int(_inside(lo, hi, edges[i, 1])) != flip) << 8)
                    v = j | ((int(_inside(lo, hi, edges[j, 1])) != flip) << 8)
                    w = k | ((int(_inside(lo, hi, edges[k, 1])) != flip) << 8)
                    p = _write(path, mass, seen, p, _path(u, v, w, 2 - cyclic), lo, hi, weight, flip)
                    flip = not flip
    if p != len(path):
        raise ValueError("incomplete K3 coordinates")


@njit(cache=True, nogil=True)
def issue(ids, graph, parts, offsets, path, mass, low, high, off, partial):
    ao, bo, atoms, bonds = graph
    edges = np.empty((256, 2), np.int64)
    weights = np.empty(128, np.float64)
    for t, d in enumerate(ids):
        a, b = ao[d], bo[d]
        n, m = ao[d + 1] - a, bo[d + 1] - b
        if n > 128 or m > 256:
            raise ValueError("native capacity")
        for j in range(n):
            w = atoms[a + j]
            weights[j] = MASSES[w & 15] + MASSES[1] * ((w >> 7) & 15)
        for i in range(m):
            w = bonds[b + i]
            edges[i, 0], edges[i, 1] = w & 255, (w >> 8) & 255
        e = edges[:m]
        labels = plan.cycle._labels(n, e)
        s, f = offsets[d], offsets[d + 1]
        p, z = path[s:f], mass[s:f]
        start, h = off[t], off[t + 1]
        if h - start > len(p):
            raise ValueError("oversized fragment bank")
        if h > start:
            _project(low[start:h], high[start:h], n, e, labels, weights, p, z)
        if partial:
            _missing(n, e, labels, weights[:n], p, z, h - start)
        elif h - start != len(p):
            raise ValueError("short masks")
        counts = np.zeros(4, np.int32)
        for i in range(len(p)):
            counts[p[i] >> 27] += 1
            if not z[i] > 0:
                raise ValueError("empty fragment")
        for c in range(1, 4):
            if counts[c] != parts[d, c]:
                raise ValueError("fragment count drift")
        order = z.argsort()
        p[:] = p[order]
        z[:] = z[order]
