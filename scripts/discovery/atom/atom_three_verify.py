"""Read-only signed release check by direct disconnection of all three stored bonds."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit

from casmi import fragments, usage
from casmi.compile_cache import grant
from scripts.discovery import atom_three_plan as plan
from scripts.discovery import atom_three_sources as src
from scripts.discovery import atom_three_store as store
from scripts.discovery.refit_model_data import digest, require

SAMPLE = "6563892d8fd34782368693cc5945899d5d3168892e12183dac8d774ac67dce91"
MASSES = plan.build.MASSES


@njit(cache=True, nogil=True)
def verify(ids, graph, off, path, mass):
    ao, bo, atom, bond = graph
    keep = np.empty(3, np.int32)
    lost = np.empty(3, np.int32)
    counts = np.zeros(4, np.int64)
    largest = 0.0
    for d in ids:
        n = ao[d + 1] - ao[d]
        edges = bond[bo[d] : bo[d + 1]]
        u, v = edges & 255, (edges >> 8) & 255
        adj = fragments._adjacency(n, u, v)
        weights = np.empty(n, np.float64)
        for i in range(n):
            x = atom[ao[d] + i]
            weights[i] = MASSES[x & 15] + MASSES[1] * ((x >> 7) & 15)
        order = np.sort(path[off[d] : off[d + 1]])
        if np.any(order[1:] == order[:-1]):
            raise ValueError("repeated path")
        for p in range(off[d], off[d + 1]):
            w = path[p]
            last = -1
            for t in range(3):
                code = w >> (9 * t)
                e = code & 255
                if e <= last or e >= len(edges):
                    raise ValueError("bad bond index")
                last = e
                keep[t] = v[e] if code & 256 else u[e]
                lost[t] = u[e] if code & 256 else v[e]
                a, b = keep[t], lost[t]
                adj[a, b >> 6] &= ~(fragments.ONE << np.uint64(b & 63))
                adj[b, a >> 6] &= ~(fragments.ONE << np.uint64(a & 63))
            lo, hi = fragments._flood(adj, keep[0])
            exact = 0.0
            for i in range(n):
                if plan.source._inside(lo, hi, i):
                    exact += weights[i]
            err = abs(mass[p] - exact)
            if err > 6e-8 * exact + 1e-9 or (p > off[d] and mass[p] < mass[p - 1]):
                raise ValueError("wrong side mass")
            largest = max(largest, err)
            for t in range(3):
                if not plan.source._inside(lo, hi, keep[t]) or plan.source._inside(lo, hi, lost[t]):
                    raise ValueError("not a boundary of the retained side")
            components = 0
            for t in range(3):
                if not plan.source._inside(lo, hi, lost[t]):
                    x, y = fragments._flood(adj, lost[t])
                    lo |= x
                    hi |= y
                    components += 1
            if components != w >> 27:
                raise ValueError("wrong number of lost components")
            counts[components] += 1
            for t in range(3):
                a, b = keep[t], lost[t]
                adj[a, b >> 6] |= fragments.ONE << np.uint64(b & 63)
                adj[b, a >> 6] |= fragments.ONE << np.uint64(a & 63)
    return counts, largest


def check_slots(role, graph, table):
    if role == "literal":
        inputs = plan.local.issued.inputs
        spec = plan.read_receipt(inputs.data.ROOT / "inputs.json", inputs.local.literal.INPUT)
        for name in inputs.data.PANELS:
            data = inputs.data.archive.load(inputs.data.ROOT / f"{name}.npz", spec["files"][name])
            pos = store.prefix(name)
            cols, shape = plan.menus.addresses(data.owner, len(data.owners))
            index = np.zeros(shape, np.int32)
            index[data.owner, cols] = data.index
            require(
                np.array_equal(index.ravel()[pos], data.index[plan.local.incumbent(name).top]),
                "literal order",
            )
            native = plan.build.graphs.GraphTable(
                torch.from_numpy(index.ravel()), *(torch.as_tensor(a) for a in graph)
            )
            table.check(native, pos)
        return
    if role == "fit":
        m = plan.fit.load(plan.menus.MENU)
        menu = plan.menus.Menu(
            role, m.owners, m.sid, m.groups, m.valid, m.scores.astype(np.float32), m.native
        )
    else:
        menu = plan.menus.w1() if role == "w1" else plan.menus.products()[role]
    pos = store.prefix(role, menu)
    root = plan.build.graphs.ROOT / role
    spec = plan.read_receipt(root / "receipt.json", plan.build.graphs.PINS[role])
    idx = plan.build.read(root, spec, "index", "<i4", (spec["counts"]["index"],))
    native = plan.build.graphs.GraphTable(torch.from_numpy(idx.copy()), *(torch.as_tensor(a) for a in graph))
    table.check(native, pos)


def run(pool):
    _, x = src.load()
    sample = plan.read_receipt(store.ROOT / "sample.json", SAMPLE)
    y = plan.archive.load(store.ROOT / "sample.npz", sample["sha256"])
    for role, ids, key in src.roles(x):
        proof = store._proof(role, store.PINS[role])
        require(proof["sample"] == SAMPLE and proof["code"] == sample["code"], "changed sample code")
        table = store.load(role, store.PINS[role], "cpu")
        graph = plan.native(role, pool)
        check_slots(role, graph, table)
        off, mass, path, active = (v.numpy() for v in table)
        length = np.diff(off)
        require(
            np.array_equal(np.flatnonzero(active)[1:], ids)
            and np.all(length[~active] == 0)
            and np.array_equal(length[ids], x.parts[key, 1:].sum(1)),
            "wrong local scatter",
        )
        rare = (y.kind[key] >= 3) | (y.kind[key] == 1)
        heavy = (y.kind[key] == 2) & (x.row[key] >= 0)
        picked = np.unique(
            np.r_[
                ids[rare],
                ids[heavy][::32],
                ids[:: max(1, len(ids) // 128)],
                ids[np.argsort(length[ids])[-5:]],
            ]
        )

        def task(batch, graph=graph, off=off, path=path, mass=mass):
            return verify(batch, graph, off, path, mass)

        calls = list(pool.map(task, np.array_split(picked, 32)))
        print(
            role,
            len(picked),
            np.sum([c[0] for c in calls], 0),
            max(c[1] for c in calls),
            usage.process(),
            flush=True,
        )
        del graph, table, path, mass, active, off, task
    print(digest(__file__), usage.process())


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        run(pool)
    print(scope.report())
