"""Balanced contacts calibrated against every same-side H-transfer on FIT scaffolds."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse import completion as c
from casmi.inverse import completion_density as density
from casmi.structure.certify import BOND_LABELS, csr_of
from casmi.structure.pickled import ATOMIC_NUMBERS

COLUMNS = ("independent", "rewired", "bridges", "mean_degree", "min_degree", "mean_sites")


@njit(cache=True)
def assignments(keys, lengths):
    """Each legal endpoint gets its exact occupied atom and neighbour labels."""
    ptr = np.zeros(len(keys) + 1, np.int64)
    for i in range(len(keys)):
        for node in keys[i, 1 : keys[i, 0] + 1]:
            ptr[i + 1] += bool((node & c.PORT) or ((node >> 13) & 31))
        ptr[i + 1] += ptr[i]
    rows = np.empty((ptr[-1], 8), np.int64)
    move = (1 << 18) - c.H
    for i, length in enumerate(lengths):
        atoms, bonds, order, root = c.graph(keys[i, :length])
        off, nbr, bond = csr_of(len(atoms), bonds, order)
        labels = density.labels_for(atoms, off, bond, root)
        k = ptr[i]
        density.endpoint(rows[k], labels, off, nbr, bond, root, -1)
        labels[root] -= move
        for v in range(len(labels)):
            if root != v and ((atoms[v] >> 13) & 31):
                k += 1
                labels[v] += move
                density.endpoint(rows[k], labels, off, nbr, bond, v, -1)
                labels[v] -= move
        if k + 1 != ptr[i + 1]:
            raise ValueError("lost site assignment")
    return rows, ptr


@njit(cache=True)
def counts(classes, ptr, cuts, weight):
    n = classes.max() + 1
    observed = np.zeros((n, n), np.float64)
    rewired = np.zeros_like(observed)
    for j in range(len(cuts)):
        _, u, v = cuts[j]
        x, y = classes[ptr[u]], classes[ptr[v]]
        w = weight[j] * 0.5
        observed[x, y] += w
        observed[y, x] += w
        for direction in range(2):
            moving, fixed = (u, y) if direction == 0 else (v, x)
            unit = w * 0.5 / (ptr[moving + 1] - ptr[moving])
            for trial in range(ptr[moving], ptr[moving + 1]):
                dest = classes[trial]
                rewired[dest, fixed] += unit
                rewired[fixed, dest] += unit
    return observed, rewired


def fit(keys, lengths, cuts):
    """The alternative prior and scaffold-matched null share exact hierarchical contexts."""
    owners = cuts[:, 0]
    weight = 1.0 / np.bincount(owners)[owners]
    contexts, ptr = assignments(keys, lengths)
    base, ids = np.unique(contexts[:, 0], return_inverse=True)
    full, addresses = np.unique(contexts, axis=0, return_inverse=True)
    if len(full) > 4096:
        raise ValueError("dense FIT contact table exceeds the memory contract")

    def ratios(values, parent):
        actual, rewired = counts(values.ravel(), ptr, cuts, weight)
        if not np.allclose([actual.sum(), rewired.sum()], weight.sum()):
            raise ValueError("unbalanced reference or null")
        marginal = actual.sum(1) / np.sqrt(weight.sum())
        random = marginal[:, None] * marginal[None, :]
        independent, matched = (parent[0], parent[1]) if parent is not None else (1.0, 1.0)
        return np.stack(
            [
                (actual + 0.5) / (random + 0.5 / independent),
                (actual + 0.5) / (rewired + 0.5 / matched),
            ]
        )

    broad = ratios(ids, None)
    p = np.searchsorted(base, full[:, 0])
    detail = ratios(addresses, broad[:, p[:, None], p])
    return base, full, broad, detail


@njit(cache=True)
def likelihood(a, b, tables):
    base, full, broad, detail = tables
    x = density._lookup(a, full)
    y = density._lookup(b, full)
    if x >= 0 and y >= 0:
        return detail[0, x, y], detail[1, x, y]
    x, y = np.searchsorted(base, a[0]), np.searchsorted(base, b[0])
    if x == len(base) or y == len(base) or base[x] != a[0] or base[y] != b[0]:
        return 1.0, 1.0
    return broad[0, x, y], broad[1, x, y]


@njit(cache=True)
def summarize(atoms, edges, order, tables, out):
    """A disconnected drawing has no balanced full-set splice explanation."""
    off, nbr, bond = csr_of(len(atoms), edges, order)
    if not len(atoms):
        raise ValueError("missing graph")
    seen = np.empty(len(atoms), np.bool_)
    queue = np.empty(len(atoms), np.int64)
    c._connected(0, off, nbr, bond, -1, seen, queue)
    if not seen.all():
        out[2] = -1
        return
    cuts = density.bridges(off, nbr, bond)
    if not cuts:
        return
    labels = density.labels_for(atoms, off, bond, -1)
    a, b = np.empty(8, np.int64), np.empty(8, np.int64)
    independent = matched = degree = alternatives = 0.0
    min_degree = len(atoms)
    h_sites = np.count_nonzero((atoms >> 13) & 31)
    for u, v in cuts:
        density.endpoint(a, labels, off, nbr, bond, u, v)
        density.endpoint(b, labels, off, nbr, bond, v, u)
        r, t = likelihood(a, b, tables)
        independent += 1.0 / r
        matched += 1.0 / t
        for node in (u, v):
            d = off[node + 1] - off[node]
            degree += d
            min_degree = min(min_degree, d)
        alternatives += h_sites + 2 - int(bool((atoms[u] >> 13) & 31)) - int(bool((atoms[v] >> 13) & 31))
    n = len(cuts)
    out[0] = np.log(n / independent)
    out[1] = np.log(n / matched)
    out[2] = n
    out[3] = degree / (2 * n)
    out[4] = min_degree
    out[5] = alternatives / n


@njit(cache=True, nogil=True)
def scores(rows, tables):
    """Exact physical certificates in the generated ledger."""
    values = np.zeros((len(rows), len(COLUMNS)), np.float32)
    for j, row in enumerate(rows):
        n = row[0]
        raw = row[n + 1 : row[-1]]
        edges = np.empty((len(raw), 2), np.int64)
        order = np.empty(len(raw), np.int64)
        for i, e in enumerate(raw):
            edges[i, 0] = e // BOND_LABELS // n
            edges[i, 1] = e // BOND_LABELS % n
            order[i] = e % BOND_LABELS
        summarize(row[1 : n + 1].astype(np.int64), edges, order, tables, values[j])
    return values


@njit(cache=True, nogil=True)
def sites(rows, tables):
    """Exact original atom sites. Redirect every marked contraction to the full graph reader."""
    values = np.zeros((len(rows), len(COLUMNS)), np.float32)
    for j, row in enumerate(rows):
        n = np.count_nonzero(row[:, 0])
        if not n:
            continue
        if (row[:n, 2] >= 64).any():
            values[j, 2] = -2
            continue
        atoms = np.empty(n, np.int64)
        edges = np.empty((n * 2, 2), np.int64)
        order = np.empty(n * 2, np.int64)
        m = 0
        for u in range(n):
            atom = row[u]
            z = ATOMIC_NUMBERS[atom[0] - 1]
            atoms[u] = z | ((atom[1] // 8 + 8) << 8) | ((atom[1] & 7) << 13)
            for token in atom[4:]:
                if token and (token & 63) > u + 1:
                    edges[m, 0] = u
                    edges[m, 1] = (token & 63) - 1
                    order[m] = (token >> 6) + 1
                    m += 1
        summarize(atoms, edges[:m], order[:m], tables, values[j])
    return values
