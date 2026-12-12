"""Exhaustive priority-equivalence audit, independent of the fixed reader."""

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import atom_twins_graph as g
from scripts.discovery import atom_twins_store as store
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import require, digest


@njit(cache=True)
def differences(coarse, rich, mult, n, keys, detail, occupancy):
    flags = 0
    for j in range(n):
        k = 0
        while k < n and coarse[j] != keys[k]:
            k += 1
        if k == n:
            flags |= 1
            continue
        if rich[j] != detail[k]:
            flags |= 2
        if mult[j] != occupancy[k]:
            flags |= 4
    return flags


@njit(cache=True)
def audit(atom, bond, keys, detail, occupancy, n):
    order = np.full((8, 5), -1, np.int16)
    coarse = np.zeros(8, np.uint64)
    rich = np.zeros(8, np.uint64)
    g.choose(atom, bond, order, coarse)
    if (order[:, 0] >= 0).sum() != n:
        raise ValueError("orbit size")
    winner = np.uint64(0)
    for j in range(n):
        i, s, t, r, _ = order[j]
        winner += coarse[j]
        g.edit(atom, bond, i, s, t, r)
        rich[j] = g.fingerprint(atom, bond, True)
        g.edit(atom, bond, i, t, s, r)
    observed = differences(coarse, rich, order[:, 4], n, keys, detail, occupancy)
    tied = observed
    edges, side, inc, ok = g.context(atom, bond)
    counts = np.ones(8, np.int32)
    if order[0, 3] < 0:
        sites = np.empty(8, np.int32)
        win, host = order[0, 0], order[0, 1]
        width = 0
        for u in range(len(atom)):
            width += g.tree._in(side, win, u) != g.tree._in(side, win, host)
        for i in range(len(bond)):
            if not ok[i]:
                continue
            for s in edges[i]:
                if not g.host(atom[s]) or ((atom[s] >> 4) & 7) < 2:
                    continue
                size = 0
                for u in range(len(atom)):
                    size += g.tree._in(side, i, u) != g.tree._in(side, i, s)
                if size != width:
                    continue
                k = g.placements(atom, bond, side, inc, i, s, sites, counts, coarse, rich)
                if k == n and coarse[:n].sum() == winner:
                    tied |= differences(coarse, rich, counts, n, keys, detail, occupancy)
    else:
        for i in range(len(bond)):
            if not ok[i]:
                continue
            for j in range(i):
                if not ok[j] or bond[i] >> 16 != bond[j] >> 16:
                    continue
                a, b = edges[i]
                c, d = edges[j]
                if a in (c, d) or b in (c, d):
                    continue
                s = a if g.tree._in(side, i, a) == g.tree._in(side, i, c) else b
                t = c if g.tree._in(side, j, c) == g.tree._in(side, j, a) else d
                if not g.host(atom[s]) or atom[s] != atom[t] or inc[s] != inc[t]:
                    continue
                g.edit(atom, bond, i, s, t, j)
                coarse[1] = g.fingerprint(atom, bond, False)
                if coarse[0] != coarse[1] and coarse[0] + coarse[1] == winner:
                    rich[1] = g.fingerprint(atom, bond, True)
                    tied |= differences(coarse, rich, counts, n, keys, detail, occupancy)
                g.edit(atom, bond, i, t, s, j)
    return observed, tied


@njit(cache=True)
def flags(index, graph, weight):
    ao, bo, a, b = graph
    status = np.zeros((*index.shape, 2), np.uint8)
    keys = np.zeros(8, np.uint64)
    detail = np.zeros(8, np.uint64)
    for i, ids in enumerate(index):
        n = 0
        for d in ids:
            if not d:
                break
            atom = a[ao[d] : ao[d + 1]]
            bond = b[bo[d] : bo[d + 1]]
            keys[n] = g.fingerprint(atom, bond, False)
            detail[n] = g.fingerprint(atom, bond, True)
            n += 1
        for t, d in enumerate(ids[:n]):
            x, y = a[ao[d] : ao[d + 1]].copy(), b[bo[d] : bo[d + 1]].copy()
            status[i, t, 0], status[i, t, 1] = audit(x, y, keys, detail, weight[i], n)
    return status


def run(scope):
    menu, t = store.load(store.PIN, "cpu", False)
    meta, blocks = store._manifest(store.PIN)
    weight = np.zeros_like(menu.valid, dtype=np.int16)
    for key, spec in blocks.items():
        files = spec["files"]
        root = store.ROOT / key
        gr = archive.load(root / "graph.npz", files["graph"])
        proof = archive.load(root / "provenance.npz", files["provenance"])
        weight[gr.rows] = proof.moves[gr.index, 4]
    graph = tuple(getattr(t.table, k).numpy() for k in ("atom_off", "bond_off", "atom", "bond"))
    status = flags(t.table.index.numpy().reshape(weight.shape), graph, weight)
    summary = {}
    for key, partition in (("train", meta.train), ("validation", meta.validation)):
        x = status[partition]
        counts = (x > 0).any(axis=1).sum(axis=0)
        summary[key] = dict(
            owners=counts.tolist(),
            members=(x > 0).sum((0, 1)).tolist(),
            by_flag=[np.bincount(x[:, :, j].ravel()).tolist() for j in (0, 1)],
        )
    require(np.sum(status[:, :, 0] & 2 != 0) == 16, "signed discrepancy not reproduced")
    print(summary, "held rows", np.flatnonzero(meta.validation & (status > 0).any((1, 2))), flush=True)
    pin = archive.save(store.ROOT / "ties.npz", status=status)
    archive.publish(
        store.ROOT / "ties.json",
        scope,
        sha256=pin,
        release=store.PIN,
        program=digest(__file__),
        stats=summary,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
