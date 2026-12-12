"""Align the two attachment sites of an exact single-end edit on the mapped molstore."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.eval.replay import require
from casmi.structure.certify import csr_of
from scripts.discovery.frontier_attach import _whole, expand_graph
from scripts.discovery.frontier_ions import _rooted
from scripts.discovery.frontier_repair import _atom_label, _component

H = ELEMENT_INDEX["H"]


class Site(NamedTuple):
    edge: int
    anchor: int
    alternate: int
    fixed: int
    residue: np.ndarray
    delta: np.ndarray
    shift: float
    distance: np.ndarray


def possible(a, b):
    """Necessary conditions untouched by exchanging an attached residue and H."""
    x, e, f = a
    y, d, g = b
    if len(x) != len(y) or len(e) != len(d):
        return False
    for atoms in (x, y):
        if np.any((atoms[:, 2] >= 4) | (atoms[:, 3] == 0) | (atoms[:, 3] == 4)):
            return False

    def signature(atoms):
        return sorted(atoms[:, [0, 3, 4, 5, 6]].copy().view("V5").ravel().tolist())

    return signature(x) == signature(y) and np.array_equal(np.sort(f[:, 0]), np.sort(g[:, 0]))


def marked(graph):
    """Matching marked components are the fixed ends, not the edited sites."""
    _, bonds, types = graph
    where = [(k, s) for k in range(len(bonds)) if types[k, 0] == 1 and not types[k, 2] for s in (0, 1)]
    return {code.tobytes(): edge for code, edge in zip(_rooted(*graph), where, strict=True)}


@njit(cache=True, nogil=True)
def _locate(atoms, ends, feats, k, side, target):
    """Find the destination on this graph that produces the peer's entire certificate."""
    n = len(atoms)
    e = ends.astype(np.int64)
    b = feats[:, 0].astype(np.int64)
    site = e[k, 1 - side]
    anchor = e[k, side]
    labels = np.empty(n, np.int64)
    for i in range(n):
        labels[i] = _atom_label(atoms[i], int(atoms[i, 2]))
    labels[site] += 1 << 16
    adj, neighbors, ids = csr_of(n, e, np.arange(len(e)))
    residue = np.zeros(n, np.bool_)
    queue = np.empty(n, np.int64)
    _component(anchor, adj, neighbors, ids, k, k, residue, queue)
    if residue[site]:
        raise ValueError("cut inside ring")
    for dest in range(n):
        if residue[dest] or site == dest or not atoms[dest, 2]:
            continue
        e[k, 1 - side] = dest
        labels[dest] -= 1 << 16
        ok = np.array_equal(_whole(labels, e, b), target)
        labels[dest] += 1 << 16
        if ok:
            return dest, residue
    return -1, residue


def locate(graph, edge, peer):
    atoms, ends, types = graph
    k, side = edge
    i, j = map(int, (ends[k, 1 - side], ends[k, side]))
    dest, residue = _locate(atoms, ends, types, k, side, peer)
    require(dest >= 0, "shared bridge without a realizing attachment")
    delta = np.bincount(atoms[residue, 0], minlength=len(ELEMENT_MASSES)).astype(np.int64)
    delta[H] += int(atoms[residue, 2].sum()) - 1
    distance = np.full((2, len(atoms)), 999, dtype=np.int64)
    adj, neighbors, _ = csr_of(len(atoms), ends, np.arange(len(ends)))
    for d, root in zip(distance, (i, dest), strict=True):
        d[root] = 0
        queue = [root]
        for u in queue:
            for v in neighbors[adj[u] : adj[u + 1]]:
                if d[v] == 999:
                    d[v] = d[u] + 1
                    queue.append(v)
    require((distance < 999).all(), "disconnected molecule")
    return Site(k, i, dest, j, residue, delta, float(delta @ ELEMENT_MASSES), distance)


def align(a, b):
    """Return a site description in each candidate's atom order, invariant to pair reversal."""
    if not possible(a, b):
        return None
    roots = marked(a), marked(b)
    both = roots[0].keys() & roots[1].keys()
    if not both:
        return None
    ca, cb = [np.frombuffer(expand_graph(g, expand=False).original, np.int32) for g in (a, b)]
    if np.array_equal(ca, cb):
        return None
    sites = []
    for key in sorted(both):
        x = locate(a, roots[0][key], cb)
        y = locate(b, roots[1][key], ca)
        require(np.array_equal(x.delta, y.delta), "different moving group inventories")
        sites.append((x, y))
    return min(sites, key=lambda p: int(p[0].residue.sum()))
