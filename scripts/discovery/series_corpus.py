"""Query-independent rooted chemical series, exclusively from admitted public graphs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from casmi import usage
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import analog_parent_graphs as graphs
from casmi.inverse import local_transduction as law
from casmi.structure.certify import certificate, csr_of, digest
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import observed_search, observed_sites
from scripts.discovery import observed_writer_control as ctrl
from scripts.discovery import writer_balanced as io
from scripts.discovery.frontier_repair import _component

ROOT = Path("data/tmp/discovery_series_20261212")
SOURCE = Path("data/tmp/discovery_analog_parent_20261212/parent/admitted.npz")
ADMITTED = "116b0ae166fd2c660a174b9b0c35ad290e2a2696cdefdf8de14e55659166efd1"
PORT = 1 << 20
H = 1 << 13
# Core and substituent digests, masses, atom counts, original row and oriented cut.
DTYPE = np.dtype("u8,u8,f8,f8,i4,i2,u1,u1")


def roster():
    with np.load(checked(SOURCE, ADMITTED), allow_pickle=False) as z:
        sid = np.cumsum(z["gaps"], dtype=np.int64) - 1
        natural = np.unpackbits(z["natural"], count=len(sid)).astype(bool)
    banned = np.union1d(*(observed_search.exclusions(r) for r in io.ROLES))
    return np.setdiff1d(sid[natural], banned, assume_unique=True).astype(np.int32)


@njit(cache=True)
def piece(labels, ends, order, nodes, root):
    mapping = np.full(len(labels), -1, np.int64)
    marks = np.empty(len(nodes), np.int64)
    mass = 0.0
    charge = 0
    for j, v in enumerate(nodes):
        mapping[v] = j
        a = labels[v] & (law.RING - 1)
        marks[j] = a + PORT * (v == root)
        mass += ELEMENT_MASSES[ELEMENT_OF[a & 255]] + ELEMENT_MASSES[1] * (a >> 13)
        charge += ((a >> 8) & 31) - 16
    if charge:
        return np.empty(0, np.int64), 0.0
    e = np.empty_like(ends)
    b = np.empty_like(order)
    k = 0
    for j in range(len(ends)):
        u, v = mapping[ends[j, 0]], mapping[ends[j, 1]]
        if min(u, v) >= 0:
            e[k, 0], e[k, 1] = u, v
            b[k] = order[j]
            k += 1
    return certificate(marks, *csr_of(len(nodes), e[:k], b[:k])), mass


@njit(cache=True)
def pairs(labels, ends, order):
    n = len(labels)
    out = []
    if n < 4 or n > 255:
        return out
    off, nbr, idx = csr_of(n, ends, np.arange(len(ends)))
    cyclic, ok = law._cycles(n, ends, off, nbr, idx)
    if not ok:
        return out
    nodes = np.arange(n)
    labels = labels.copy()
    for v in range(n):
        if (labels[v] & (law.RING - 1)) >> 13:
            labels[v] -= H
            core, mass = piece(labels, ends, order, nodes, v)
            labels[v] += H
            if len(core):
                out.append((core, np.array([0], np.int64), mass, ELEMENT_MASSES[1], -1 - v))
    seen = np.empty(n, np.bool_)
    for j in range(len(order)):
        if order[j] != 1 or cyclic[j]:
            continue
        seen[:] = False
        u, v = ends[j, 0], ends[j, 1]
        k = _component(u, off, nbr, idx, j, j, seen, nodes)
        if min(k, n - k) > 18 or max(k, n - k) < 4:
            continue
        if _component(v, off, nbr, idx, j, j, seen, nodes[k:]) != n - k:
            raise ValueError("bad cut")
        left, m = piece(labels, ends, order, nodes[:k], u)
        right, r = piece(labels, ends, order, nodes[k:], v)
        if len(left) and len(right):
            if k >= n - k:
                out.append((left, right, m, r, 2 * j))
            if n - k >= k:
                out.append((right, left, r, m, 2 * j + 1))
    return out


@njit(nogil=True, cache=True)
def edges(sid, graph):
    ao, _, bo, _, _ = graph
    result = np.empty(ao[-1] + 2 * bo[-1], dtype=DTYPE)
    k = 0
    for i in range(len(sid)):
        start = k
        for a, b, m, r, cut in pairs(*graphs._native(i, *graph)):
            da, db = digest(a), digest(b)
            if any_pair(result, start, k, da, db):
                continue
            result[k]["f0"] = da
            result[k]["f1"] = db
            result[k]["f2"] = m
            result[k]["f3"] = r
            result[k]["f4"] = sid[i]
            result[k]["f5"] = cut
            result[k]["f6"] = a[0]
            result[k]["f7"] = b[0]
            k += 1
    return result[:k].copy()


@njit(cache=True)
def any_pair(result, start, k, da, db):
    for j in range(start, k):  # noqa: SIM110 - Numba
        if result[j]["f0"] == da and result[j]["f1"] == db:
            return True
    return False


def chunks(sid):
    for sl, t in observed_sites.ordered(ctrl.mount.CATALOGUE / "graph", sid, ctrl.GRAPH):
        io.require(not t["status"].any(), "refused graph")
        yield sid[sl], graphs.compact(*(t[x] for x in ("atom_off", "atom", "bond_off", "bond", "bond_feat")))


def run(scope):
    ROOT.mkdir(exist_ok=True)
    sid = roster()
    print(len(sid), flush=True)
    n = 0
    path = ROOT / "edges.bin"
    with path.open("xb") as f, ThreadPoolExecutor(grant()) as pool:
        from collections import deque

        q = deque()
        for ids, g in chunks(sid):
            q.append(pool.submit(edges, ids, g))
            if len(q) >= 2 * grant():
                block = q.popleft().result()
                block.tofile(f)
                n += len(block)
        for task in q:
            block = task.result()
            block.tofile(f)
            n += len(block)
    io.require(path.stat().st_size == n * DTYPE.itemsize, "incomplete index")
    path.chmod(0o444)
    io.publish(
        ROOT / "edges.json",
        scope,
        edges=n,
        parents=len(sid),
        inventory=ADMITTED,
        roster=io.sha(sid),
        graph=ctrl.GRAPH,
        program=io.digest(__file__),
        payload=io.digest(path),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
