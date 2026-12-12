"""Estimate how probable a proposed join is relative to pairing independent donor sites."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse.completion import RING, graph
from casmi.structure.certify import BOND_LABELS, csr_of


@njit(cache=True)
def labels_for(atoms, off, bond, port):
    labels = np.empty(len(atoms), np.int64)
    for i, cell in enumerate(atoms):
        degree = off[i + 1] - off[i] + (i == port)
        aromatic = False
        for pos in range(off[i], off[i + 1]):
            aromatic |= bond[pos] == 4
        labels[i] = (cell & (RING - 1)) | (degree << 18) | (aromatic << 28)
    return labels


@njit(cache=True)
def endpoint(out, labels, off, nbr, bond, root, cut):
    """A sorted multiset. Never merge a site with a hash collision or truncate a neighbour."""
    out[:] = 0
    out[0] = labels[root]
    n = 1
    for pos in range(off[root], off[root + 1]):
        v = nbr[pos]
        if v == cut:
            continue
        if n == len(out):
            raise ValueError("unsupported occupied valence")
        contact = (labels[v] << 3) | bond[pos]
        j = n
        while j > 1 and out[j - 1] > contact:
            out[j] = out[j - 1]
            j -= 1
        out[j] = contact
        n += 1


@njit(cache=True)
def classes(keys, lengths):
    """Describe a training side as it would appear in an uncut molecule."""
    out = np.empty((len(keys), 8), np.int64)
    for i, length in enumerate(lengths):
        atoms, ends, order, root = graph(keys[i, :length])
        off, nbr, bond = csr_of(len(atoms), ends, order)
        labels = labels_for(atoms, off, bond, root)
        endpoint(out[i], labels, off, nbr, bond, root, -1)
    return out


def joint(ids, cuts):
    """Sample one available cut per training owner, then orient the bond uniformly."""
    ids = np.asarray(ids).ravel().astype(np.int64)
    owner, a, b = cuts.T
    if not len(owner) or (owner < 0).any() or cuts[:, 1:].min() < 0 or cuts[:, 1:].max() >= len(ids):
        raise ValueError("invalid paired addresses")
    weight = 0.5 / np.bincount(owner)[owner]
    x, y = ids[a], ids[b]
    left, right = np.r_[x, y], np.r_[y, x]
    mass = np.tile(weight, 2)
    total = mass.sum()
    marginal = np.bincount(left, weights=mass, minlength=int(ids.max()) + 1)
    pair = left * len(marginal) + right
    values, inverse = np.unique(pair, return_inverse=True)
    return marginal / np.sqrt(total), values, np.bincount(inverse.ravel(), weights=mass)


def fit(contexts, cuts):
    coarse, coarse_id = np.unique(contexts[:, 0], return_inverse=True)
    rich, rich_id = np.unique(contexts, axis=0, return_inverse=True)
    return (coarse, *joint(coarse_id, cuts)), (rich, *joint(rich_id, cuts))


@njit(cache=True)
def _lookup(key, table):
    """Exact binary search in the small lexicographically sorted FIT inventory."""
    lo, hi = 0, len(table)
    while lo < hi:
        mid = (lo + hi) // 2
        for j in range(len(key)):
            if table[mid, j] < key[j]:
                lo = mid + 1
                break
            if table[mid, j] > key[j]:
                hi = mid
                break
        else:
            return mid
    return -1


@njit(cache=True)
def _ratio(x, y, marginal, edges, count, parent):
    if x < 0 or y < 0:
        return parent
    key = x * len(marginal) + y
    i = np.searchsorted(edges, key)
    observed = count[i] if i < len(edges) and edges[i] == key else 0.0
    return (observed + 0.5) / (marginal[x] * marginal[y] + 0.5 / parent)


@njit(cache=True)
def ratio(a, b, coarse, rich):
    headers = coarse[0]
    x, y = np.searchsorted(headers, a[0]), np.searchsorted(headers, b[0])
    if x == len(headers) or y == len(headers) or headers[x] != a[0] or headers[y] != b[0]:
        return 1.0
    parent = _ratio(x, y, coarse[1], coarse[2], coarse[3], 1.0)
    return _ratio(_lookup(a, rich[0]), _lookup(b, rich[0]), rich[1], rich[2], rich[3], parent)


@njit(cache=True)
def bridges(off, nbr, bond):
    """All balanced single bridges in one iterative low-link traversal."""
    n = len(off) - 1
    threshold = max(3, (n + 2) // 3)
    parent = np.full(n, -1, np.int64)
    enter = np.full(n, -1, np.int64)
    low = np.empty(n, np.int64)
    next_edge = off[:-1].copy()
    size = np.ones(n, np.int64)
    order = np.empty(n, np.int64)
    decisions = []
    clock, node = 1, np.int64(0)
    enter[0] = low[0] = 0
    while node >= 0:
        if next_edge[node] < off[node + 1]:
            edge = next_edge[node]
            next_edge[node] += 1
            w = nbr[edge]
            if enter[w] < 0:
                parent[w] = node
                order[w] = bond[edge]
                enter[w] = low[w] = clock
                clock += 1
                node = w
            elif w != parent[node]:
                low[node] = min(low[node], enter[w])
        else:
            p = parent[node]
            if p >= 0:
                if low[node] > enter[p] and order[node] == 1 and threshold <= size[node] <= n - threshold:
                    decisions.append((p, node))
                size[p] += size[node]
                low[p] = min(low[p], low[node])
            node = p
    if clock != n:
        raise ValueError("disconnected completion")
    return decisions


@njit(cache=True, nogil=True)
def log_density(rows, coarse, rich):
    """Return log harmonic and log arithmetic bridge ratios, including all admissible sites."""
    result = np.empty((len(rows), 2), np.float32)
    a = np.empty(8, np.int64)
    b = np.empty(8, np.int64)
    for i, row in enumerate(rows):
        n = row[0]
        entries = row[n + 1 : row[-1]]
        pairs = np.empty((len(entries), 2), np.int64)
        order = np.empty(len(entries), np.int64)
        for j, e in enumerate(entries):
            edge = e // BOND_LABELS
            pairs[j, 0] = edge // n
            pairs[j, 1] = edge % n
            order[j] = e % BOND_LABELS
        off, nbr, bond = csr_of(n, pairs, order)
        labels = labels_for(row[1 : n + 1], off, bond, -1)
        direct = inverse = 0.0
        cuts = bridges(off, nbr, bond)
        if not cuts:
            raise ValueError("missing balanced decomposition")
        for u, v in cuts:
            endpoint(a, labels, off, nbr, bond, u, v)
            endpoint(b, labels, off, nbr, bond, v, u)
            value = ratio(a, b, coarse, rich)
            direct += value
            inverse += 1 / value
        result[i, 0] = np.log(len(cuts) / inverse)
        result[i, 1] = np.log(direct / len(cuts))
    return result
