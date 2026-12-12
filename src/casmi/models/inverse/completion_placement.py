"""Complete, path-invariant site choices given a physical parent and operator."""

import numpy as np
from numba import njit

from casmi.inverse import completion
from casmi.inverse import local_transduction as local
from casmi.structure import certify

EXCHANGE = -1
CHEMISTRY = 24


@njit(cache=True)
def moves(z, ends, order, rule):
    if rule < EXCHANGE or rule >= len(local.RULES):
        raise ValueError("unregistered site operator")
    if rule >= 0:
        return local._sites(z, ends, order, np.array([rule], np.int64))
    out = [(-1, -1, -1, -1)]
    out.pop()
    if len(z) > 128 or len(ends) > 511:
        return out
    adj = certify.csr_of(len(z), ends, np.arange(len(ends)))
    if not local._cycles(len(z), ends, *adj)[1]:
        return out
    for j, side, old, dest in completion.repairs(z, ends, order, 0, True):
        if j >= 0:
            out.append((j, side, old, dest))
    return out


@njit(cache=True)
def draw(z, ends, order, rule, op):
    if rule >= 0:
        return local.materialize(z, ends, order, op)
    j, side, old, dest = op
    if ends[j, side] != old or old == dest or order[j] != 1 or not ((z[dest] >> 13) & 31):
        raise ValueError("invalid edit orientation")
    atom = z.copy()
    atom[old] += completion.H
    atom[dest] -= completion.H
    edges = ends.copy()
    edges[j, side] = dest
    return atom, edges, order


@njit(cache=True, nogil=True)
def alternatives(z, ends, order, rule):
    """Canonical equality within each choice list, including all symmetry duplicates."""
    ops = moves(z, ends, order, rule)
    original = local.code(z, ends, order)
    keys = np.empty(len(ops), np.uint64)
    certificates = np.zeros((len(ops), len(z) + len(ends) + 3), np.int64)
    handles = np.empty((len(ops), 4), np.int64)
    seen = {np.uint64(0): np.int64(-1)}
    seen.clear()
    n = lost = own = 0
    for op in ops:
        a, b, c = draw(z, ends, order, rule, op)
        cert = local.code(a, b, c)
        if not len(cert):
            lost += 1
            continue
        if np.array_equal(original, cert):
            own += 1
            continue
        key = certify.digest(cert)
        if key in seen:
            if not np.array_equal(certificates[seen[key], : len(cert)], cert):
                raise ValueError("identity digest collision")
            continue
        seen[key] = n
        keys[n] = key
        handles[n] = op
        certificates[n, : len(cert)] = cert
        n += 1
    return keys[:n], handles[:n], len(ops), own, lost


@njit(cache=True)
def topology(z, ends, orders, adj, result):
    """Observable graph statistics shared across exchange and formula-changing edits."""
    off, nbr, edge = adj
    for j in range(len(z)):
        element = z[j] & 255
        h = (z[j] >> 13) & 31
        degree = off[j + 1] - off[j]
        ring = bool(z[j] & completion.RING)
        aromatic = bool(z[j] & local.AROMATIC)
        result[0] += degree >= 3
        result[1] += degree >= 4
        result[2] += degree == 1
        result[3] += degree >= 3 and ring
        result[4] += h > 0 and element != 6
        result[5] += element == 8 and h > 0
        result[6] += element == 7 and h > 0
        result[7] += degree == 1 and element == 6
        result[8] += h == 0 and not aromatic and element == 6
        hetero = 0
        carbonyl = False
        for k in range(off[j], off[j + 1]):
            v = nbr[k]
            kind = orders[edge[k]]
            other = z[v] & 255
            hetero += other != 6
            carbonyl |= kind == 2 and other == 8
            if j < v:
                result[9] += element != 6 and other != 6
                result[10] += element == other and element != 6
                result[11] += element == other and kind == 2
                result[12] += (element == 7 and other == 8) or (element == 8 and other == 7)
                result[13] += ring != bool(z[v] & completion.RING)
                result[14] += aromatic != bool(z[v] & local.AROMATIC)
                result[15] += kind == 1 and aromatic and bool(z[v] & local.AROMATIC)
                result[16] += degree * (off[v + 1] - off[v])
        result[17] += element == 6 and hetero > 1
        result[18] += element == 6 and hetero > 2
        result[19] += aromatic and hetero > 0
        result[20] += element == 6 and carbonyl
        result[21] += element == 6 and hetero > 1 and carbonyl
        result[22] += h > 0 and hetero > 0
        result[23] += ring and h > 0
