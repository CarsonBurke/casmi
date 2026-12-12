"""Local, reversible graph edits with known exact changes in elemental composition.

A precursor channel and an edit imply a mass interval for the *parent*. There is
no requirement that another isomer of the proposed molecule be in a catalogue.
Atom order is the parent's native order, compressed if a vertex is deleted.
A certificate is the drawing, not evidence of a sanitizable export. Check actual
exports with completion_raw_export before issuing or evaluating a string.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.chem import ELEMENTS, ELEMENT_INDEX, ELEMENT_MASSES
from casmi.inverse.completion import H, RING
from casmi.structure.certify import certificate, csr_of, digest
from casmi.structure.pickled import ELEMENT_OF

ADD, DROP, INSERT, CONTRACT, REPLACE, REDUCE, OXIDIZE, CLOSE, OPEN = range(9)
NAMES = ("attach", "remove", "insert", "contract", "replace", "reduce", "oxidize", "close", "open")
AROMATIC = 1 << 19
NEUTRAL = 16 << 8
VALENCE = {6: 4, 7: 3, 8: 2, 9: 1, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}


def _rules():
    # Each adjacent pair of rows is an inverse pair. Names are a physical
    # operation, atom removed, atom added, local bond order, global H change.
    rules = []
    for z, v in VALENCE.items():
        for b in range(1, min(v, 2) + 1):
            dh = v - 2 * b
            rules.extend(((ADD, 0, z, b, dh), (DROP, z, 0, b, -dh)))
        if v >= 2:
            rules.extend(((INSERT, 0, z, 1, v - 2), (CONTRACT, z, 0, 1, 2 - v)))
        for y, w in VALENCE.items():
            if z < y:
                rules.extend(((REPLACE, z, y, 0, w - v), (REPLACE, y, z, 0, v - w)))
    rules.extend(((REDUCE, 0, 0, 2, 2), (OXIDIZE, 0, 0, 1, -2)))
    rules.extend(((CLOSE, 0, 0, 0, -2), (OPEN, 0, 0, 1, 2)))
    delta = np.zeros((len(rules), len(ELEMENTS)), np.int16)
    for i, (_, x, y, _, h) in enumerate(rules):
        if x:
            delta[i, ELEMENT_OF[x]] -= 1
        if y:
            delta[i, ELEMENT_OF[y]] += 1
        delta[i, ELEMENT_INDEX["H"]] = h
    return np.array(rules, np.int64), delta


RULES, DELTA = _rules()
ALL = np.arange(len(RULES), dtype=np.int64)
MASS = DELTA @ ELEMENT_MASSES


@njit(cache=True)
def _cycles(n, ends, off, nbr, idx):
    """Mark edges on cycles using low links in one pass. Reject disconnected parents."""
    cycle = np.ones(len(ends), np.bool_)
    parent_edge = np.full(n, -1, np.int64)
    enter = np.full(n, -1, np.int64)
    low = np.empty(n, np.int64)
    cursor = off[:-1].copy()
    enter[0] = low[0] = 0
    u, tick = 0, 1
    while u >= 0:
        if cursor[u] < off[u + 1]:
            j = cursor[u]
            cursor[u] += 1
            v, edge = nbr[j], idx[j]
            if enter[v] < 0:
                parent_edge[v] = edge
                enter[v] = low[v] = tick
                tick += 1
                u = v
            elif edge != parent_edge[u]:
                low[u] = min(low[u], enter[v])
        else:
            edge = parent_edge[u]
            if edge < 0:
                break
            p = ends[edge, 0] + ends[edge, 1] - u
            cycle[edge] = low[u] <= enter[p]
            low[p] = min(low[p], low[u])
            u = p
    return cycle, tick == n


@njit(cache=True)
def _sites(labels, ends, order, rules):
    """(rule, primary vertex, secondary vertex, affected bond) for valid valence edits."""
    moves = [(-1, -1, -1, -1)]
    moves.pop()
    n = len(labels)
    if n == 0:
        return moves
    off, nbr, idx = csr_of(n, ends, np.arange(len(ends)))
    cycles, connected = _cycles(n, ends, off, nbr, idx)
    if not connected:
        return moves
    z = labels & 255
    h = (labels >> 13) & 31
    aromatic = (labels & AROMATIC) != 0
    neutral = ((labels >> 8) & 31) == 16
    adj = np.zeros((n, n), np.bool_)
    val = h.copy()
    for j, (u, v) in enumerate(ends):
        adj[u, v] = adj[v, u] = True
        val[u] += order[j]
        val[v] += order[j]
    if np.any(z < 2):
        return moves
    for k in rules:
        op, old, new, b, dh = RULES[k]
        if op == INSERT or op == OPEN or op == REDUCE or op == OXIDIZE:
            for j, (u, v) in enumerate(ends):
                if order[j] != b or not neutral[u] or not neutral[v]:
                    continue
                if op == OPEN and not cycles[j]:
                    continue
                if op == OXIDIZE or op == REDUCE:
                    if aromatic[u] or aromatic[v] or (op == OXIDIZE and min(h[u], h[v]) == 0):
                        continue
                moves.append((k, u, v, j))
            continue
        for u in range(n):
            if not neutral[u] or (old and z[u] != old):
                continue
            if op == ADD:
                if h[u] >= b and (b == 1 or not aromatic[u]):
                    moves.append((k, u, -1, -1))
            elif op == CLOSE:
                if h[u] > 0:
                    for v in range(u + 1, n):
                        if h[v] > 0 and neutral[v] and not adj[u, v]:
                            moves.append((k, u, v, -1))
            elif op == DROP:
                if n > 1 and off[u + 1] - off[u] == 1 and h[u] == b - dh:
                    j, v = idx[off[u]], nbr[off[u]]
                    if neutral[v] and order[j] == b and (b == 1 or not aromatic[v]):
                        moves.append((k, u, v, j))
            elif op == CONTRACT:
                if off[u + 1] - off[u] == 2 and h[u] == -dh:
                    i = off[u]
                    v, w = nbr[i], nbr[i + 1]
                    if neutral[v] and neutral[w] and not adj[v, w] and order[idx[i]] == order[idx[i + 1]] == 1:
                        moves.append((k, u, v, w))
            elif op == REPLACE and h[u] + dh >= 0:
                # Neutral C-H <-> pyridine N is the only aromatic exchange here.
                if aromatic[u]:
                    if off[u + 1] - off[u] != 2 or old + new != 13 or h[u] != 7 - old:
                        continue
                elif val[u] != _valence(old):
                    continue
                moves.append((k, u, -1, -1))
    return moves


_VALENCE = np.zeros(256, np.int64)
for _atom, _val in VALENCE.items():
    _VALENCE[_atom] = _val


@njit(cache=True)
def _valence(z):
    return _VALENCE[z]


@njit(cache=True)
def _edit(labels, ends, order, move):
    """Apply one enumerated site. Recompute cycle flags only when projecting features."""
    k, u, v, j = move
    op, old, new, b, dh = RULES[k]
    n, m = len(labels), len(ends)
    adding, deleting = op == ADD or op == INSERT, op == DROP or op == CONTRACT
    atom = np.empty(n + adding - deleting, np.int64)
    size = m + adding - deleting + (op == CLOSE) - (op == OPEN)
    edges = np.empty((size, 2), np.int64)
    kinds = np.empty(size, np.int64)
    if deleting:
        atom[:u] = labels[:u]
        atom[u:] = labels[u + 1 :]
        pos = 0
        for i, (x, y) in enumerate(ends):
            if x != u and y != u:
                edges[pos, 0] = x - (x > u)
                edges[pos, 1] = y - (y > u)
                kinds[pos] = order[i]
                pos += 1
        if op == DROP:
            atom[v - (v > u)] += b * H
        else:
            edges[pos, 0] = v - (v > u)
            edges[pos, 1] = j - (j > u)
            kinds[pos] = 1
        return atom, edges, kinds
    atom[:n] = labels
    if op == OPEN:
        edges[:j], kinds[:j] = ends[:j], order[:j]
        edges[j:], kinds[j:] = ends[j + 1 :], order[j + 1 :]
        atom[u] += H
        atom[v] += H
        return atom, edges, kinds
    edges[:m], kinds[:m] = ends, order
    if adding:
        atom[n] = NEUTRAL | new | ((dh + (b if op == ADD else 0)) * H)
        edges[m, 0], edges[m, 1], kinds[m] = u, n, b
        if op == ADD:
            atom[u] -= b * H
        else:
            edges[j, 0], edges[j, 1] = v, n
    elif op == REPLACE:
        atom[u] += new - old + dh * H
    elif op == CLOSE:
        atom[u] -= H
        atom[v] -= H
        edges[m, 0], edges[m, 1], kinds[m] = u, v, 1
    else:
        shift = dh // 2
        atom[u] += shift * H
        atom[v] += shift * H
        kinds[j] -= shift
    return atom, edges, kinds


@njit(cache=True, nogil=True)
def materialize(labels, ends, order, move):
    """Construct a product for fingerprint projection, updating ring membership exactly."""
    atom, edges, kinds = _edit(labels, ends, order, move)
    op = RULES[move[0], 0]
    if op == OPEN or op == CLOSE or op == INSERT:
        atom &= ~RING
        n = len(atom)
        cycle, connected = _cycles(n, edges, *csr_of(n, edges, np.arange(len(edges))))
        if not connected:
            raise ValueError("disconnected product")
        for j, (u, v) in enumerate(edges):
            if cycle[j]:
                atom[u] |= RING
                atom[v] |= RING
    return atom, edges, kinds


@njit(cache=True, nogil=True)
def code(labels, ends, order):
    return certificate(labels & (RING - 1), *csr_of(len(labels), ends, order))


@njit(cache=True, nogil=True)
def products(labels, ends, order, rules):
    """Return certificates, digests and move handles. A zero length marks a refused certificate."""
    moves = _sites(labels, ends, order, rules)
    rows = np.zeros((len(moves), len(labels) + len(ends) + 4), np.int32)
    addresses = np.zeros(len(moves), np.uint64)
    handle = np.empty((len(moves), 4), np.int64)
    for i, move in enumerate(moves):
        handle[i, :] = move
        cert = code(*_edit(labels, ends, order, move))
        if len(cert):
            addresses[i] = digest(cert)
            rows[i, : len(cert)] = cert
            rows[i, -1] = len(cert)
    return rows, addresses, handle
