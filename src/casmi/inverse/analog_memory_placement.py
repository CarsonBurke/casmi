"""Conditional site likelihood for a proposed local edit of a measured parent."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from casmi.inverse import analog_memory_local as local
from casmi.inverse import analog_memory_sites as placement
from casmi.inverse import local_transduction as edit

NAMES = ("measured", "direct", "opposite", "joint", "robust")
COLUMNS = len(NAMES)


@njit(cache=True, inline="always")
def endpoints(move):
    op = edit.RULES[move[0], 0]
    if op in (edit.DROP, edit.CONTRACT, edit.REPLACE, edit.ADD):
        return move[1], move[1]
    return move[1], move[2]


@njit(cache=True, inline="always")
def belongs(mask, atom, flip):
    return bool(mask[atom // 64] & (np.uint64(1) << np.uint64(atom % 64))) != bool(flip)


@njit(cache=True)
def pair(masks, first, hits, loss, mass, amount, moves, scores, active, weight):
    # Origin weights use the measured orientation for every arm, including
    # forced direct and opposite. Only the compatibility test changes.
    size = 0
    best = 0.0
    for h in hits:
        idx = np.int32(h[1]) * 2 + np.int32(h[2])
        w = local._agreement(h, loss, mass)
        if not weight[idx]:
            active[size] = idx
            size += 1
        weight[idx] = max(weight[idx], w)
        best = max(best, w)
    if not size:
        return 0.0
    norm = 0.0
    for j in range(size):
        norm += weight[active[j]]
    total = best * amount
    for i in range(len(moves)):
        u, v = endpoints(moves[i])
        direct = joint = 0.0
        for j in range(size):
            key = active[j]
            mask = masks[first + key // 2]
            a = belongs(mask, u, key % 2)
            b = belongs(mask, v, key % 2)
            direct += weight[key] * (2 - int(a) - int(b)) * 0.5
            if a == bool(loss) and b == bool(loss):
                joint += weight[key]
        direct /= norm
        joint /= norm
        orient = (1 - direct) if loss else direct
        scores[i, 0] += total * orient
        scores[i, 1] += total * direct
        scores[i, 2] += total * (1 - orient)
        scores[i, 3] += total * joint
        scores[i, 4] += total * math.log(0.1 + 0.9 * joint)
    for j in range(size):
        weight[active[j]] = 0.0
    return total


@njit(cache=True)
def _score(query, library, donor, d, assignment, moves, scores, counts):
    active = np.empty(2 * placement.ATOMS, np.int32)
    weight = np.zeros(2 * placement.ATOMS, np.float64)
    qa = local._total(query)
    db = local._total(library)
    if qa <= 0 or db <= 0:
        return
    for p in range(len(query)):
        signed = np.int32(assignment[p])
        if not signed:
            continue
        ip = abs(signed) - 1
        loss = np.int32(signed < 0)
        source = d * local.PEAKS + ip
        a, b = donor.starts[source], donor.starts[source + 1]
        if a == b or placement.ambiguous(query[p], library[ip], loss):
            continue
        m = query[p, loss]
        deviation = (m - library[ip, loss]) / max(local.ref.TOL_DA, local.ref.TOL_PPM * 1e-6 * m)
        amount = math.sqrt(query[p, 3] * library[ip, 3] / (qa * db)) * math.exp(-0.5 * deviation * deviation)
        w = pair(
            donor.mask,
            donor.cut_off[d],
            donor.hits[a:b],
            loss,
            library[ip, loss],
            amount,
            moves,
            scores,
            active,
            weight,
        )
        counts[loss] += w
        counts[loss + 2] += int(w > 0)


@njit(cache=True, parallel=True, nogil=True)
def evaluate(query, library, donor, rows, assigned, owner, column, off, moves):
    scores = np.zeros((len(moves), COLUMNS), np.float64)
    counts = np.zeros((len(owner), 4), np.float64)
    for i in prange(len(owner)):
        q = owner[i]
        j = column[i]
        d = rows[q, j]
        s = slice(off[i], off[i + 1])
        _score(query[q], library[d], donor, d, assigned[q, j], moves[s], scores[s], counts[i])
    return scores, counts


def groups(formula, neighborhood, archive, ids):
    """Partition matches by parent and exact formula displacement."""
    q, j = np.nonzero(neighborhood.rows[ids] >= 0)
    owner = ids[q]
    d = neighborhood.rows[owner, j]
    delta = formula[owner].astype(np.int16) - archive.whole[d, 8:24].astype(np.int16)
    rules, inverse = np.unique(edit.DELTA, axis=0, return_inverse=True)

    def as_bytes(x):
        return np.ascontiguousarray(x).view(f"V{x.itemsize * x.shape[1]}").ravel()

    lookup = as_bytes(rules)
    order = np.argsort(lookup)
    key = as_bytes(delta)
    code = order[np.minimum(len(order) - 1, np.searchsorted(lookup[order], key))]
    keep = (lookup[code] == key) & (archive.whole[d, 0] == 0) & (archive.whole[d, 6] == 128)
    kind = code[keep]
    pair = np.stack((d[keep], kind), axis=1)
    parents, group = np.unique(pair, axis=0, return_inverse=True)
    return owner[keep], j[keep], parents, group, inverse
