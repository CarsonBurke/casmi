"""Independent forward separator replay against 42022 native bond bytes."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import cluster_order as io
from scripts.discovery import cluster_order_build as build
from scripts.discovery import poly_tree as tree
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def bell():
    line = [1]
    states = []
    for _ in range(14):
        new = [line[-1]]
        for v in line:
            new.append(new[-1] + v)
        line = new
        states.append(line[0])
    return np.asarray(states, np.int64)


COST = bell()


@njit(cache=True)
def replay(x, ids, ao, bo, words):
    base, fill, stack = np.empty((3, 128, 128), np.uint8)
    seen, bag = np.empty((2, 128), np.uint8)
    saved = np.empty(128, np.int64)
    results = np.empty((len(ids), 3), np.int64)
    for i, g in enumerate(ids):
        start = x.atom_off[i]
        n = x.atom_off[i + 1] - start
        b = x.bond_off[i]
        if not 1 <= n <= 128 or n != ao[g + 1] - ao[g] or x.bond_off[i + 1] - b != bo[g + 1] - bo[g]:
            raise ValueError("wrong graph size")
        base[:n, :n] = 0
        for j in range(x.bond_off[i + 1] - b):
            w = words[bo[g] + j]
            u, v = x.src[b + j], x.dst[b + j]
            if u >= n or v >= n or u != w & 255 or v != (w >> 8) & 255:
                raise ValueError("native endpoints")
            base[u, v] = base[v, u] = 1
        fill[:n, :n] = base[:n, :n]
        seen[:n] = 0
        top = live = volume = width = peak = neighbors = 0
        for u in x.order[start : start + n]:
            if u >= n or seen[u]:
                raise ValueError("permutation")
            seen[u] = 1
            prev = live
            for v in range(n):
                bag[v] = base[u, v] and not seen[v]
            while top and stack[top - 1, u]:
                top -= 1
                live -= saved[top]
                for v in range(n):
                    bag[v] |= stack[top, v]
            for j in range(top):
                if stack[j, u]:
                    raise ValueError("messages interleaved")
            bag[u] = 0
            d = 0
            for v in range(n):
                if bag[v] != (fill[u, v] and not seen[v]):
                    raise ValueError("separator mismatch")
                if bag[v]:
                    d += 1
                    for w in range(v):
                        if bag[w]:
                            fill[v, w] = fill[w, v] = 1
            if d >= len(COST):
                raise ValueError("too wide")
            width = max(width, d)
            neighbors += d
            volume += COST[d]
            peak = max(peak, prev + COST[d])
            live += COST[d]
            saved[top] = COST[d]
            stack[top, :n] = bag[:n]
            top += 1
        if top != 1 or live != 1 or width != x.width[i]:
            raise ValueError("wrong separator accounting")
        results[i, 0], results[i, 1], results[i, 2] = neighbors, volume, peak
    return results


def baseline(x, i):
    n = x.atom_off[i + 1] - x.atom_off[i]
    edges = slice(*x.bond_off[i : i + 2])
    graph = [set() for _ in range(n)]
    for u, v in zip(x.src[edges], x.dst[edges], strict=True):
        graph[u].add(int(v))
        graph[v].add(int(u))
    live = set(range(n))
    waiting = []
    neighbors = volume = peak = 0
    while live:
        u = min(live, key=lambda v: (len(graph[v] & live), v))
        live.remove(u)
        bag = graph[u] & live
        d = len(bag)
        neighbors += d
        volume += COST[d]
        peak = max(peak, sum(COST[len(w)] for w in waiting) + COST[d])
        waiting = [w for w in waiting if u not in w] + [bag]
        for v in bag:
            graph[v] |= bag - {v}
    return np.array([neighbors, volume, peak])


def audit(role, inputs):
    slots, ids, graph = inputs
    x = io.load(role)
    require(np.array_equal(slots, x.position), "slot drift")
    meta = json.loads((io.ROOT / "receipt.json").read_bytes())["roles"][role]
    r = replay(x, ids, *graph)
    total = r.sum(axis=0)
    require(total.tolist() == [meta[k] for k in ("neighbors", "volume", "peak")], "message totals")
    base = np.array([meta[k] for k in ("base_neighbors", "basevolume", "base_peak")])
    for i in np.flatnonzero(x.width > 4):
        base -= baseline(x, i)
    return dict(
        count=len(ids),
        totals=total.tolist(),
        reference_le4=base.tolist(),
        actual_le4=r[x.width <= 4].sum(axis=0).tolist(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(1) as pool:
        doc = read_receipt(tree.ROOT / "receipt.json", tree.PIN)
        roles = {role: audit(role, inputs) for role, inputs in build.panels(pool, doc)}
        print(roles, usage.process())
        archive.publish(
            io.ROOT / "audit.json",
            scope,
            receipt=io.PIN,
            operator=digest(__file__),
            loader=digest(io.__file__),
            roles=roles,
            allow_promotion=False,
            allow_evaluation=False,
        )
