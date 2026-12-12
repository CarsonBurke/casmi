"""Resource-only alternatives for the physical reader's graph-major packing.

Treat raw (scan, drawing) requests as unique. Return one permutation per outer
call. Integrating an inner permutation requires an inverse scatter before the
graph-major reader and a separate rounding-parity check.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from scripts.v34.slate_physics import digest, receipt, require
from scripts.v35 import layout_cost as census
from scripts.v35 import layout_cost_inputs as source

CENSUS = "23d95923a134f7c986b3b6c332e26087e1519d7a0f6da47873fa7377789ea176"


def connected(owner, rows):
    """Components of the owner–drawing graph, without expanding ownership cliques."""
    if owner.ndim != 1 or owner.shape != rows.shape or not len(owner):
        raise ValueError("bad owner and drawing keys")
    _, ordered, position = np.unique(owner, return_index=True, return_inverse=True)
    _, graph = np.unique(rows, return_inverse=True)
    m = len(ordered)
    n = m + int(graph.max()) + 1
    links = csr_matrix((np.ones(len(rows), bool), (position, m + graph)), shape=(n, n))
    count, labels = connected_components(links, directed=False)
    require(count == np.unique(labels[:m]).size, "detached graph")
    return position, labels[:m], ordered


def coalesce(owner, rows, cost, workers=2, limit=census.BUDGET):
    """List of worker queues containing complete-owner outer calls as instance indices.

    Keep connected components together unless they exceed the soft capacity.
    Pack internally in original component order, balancing indivisible units by
    actual expanded fragments. No held or label information enters the dispatch.
    """
    if workers < 1 or cost.shape != owner.shape or (cost <= 0).any():
        raise ValueError("invalid worker budget or workload")
    position, labels, first = connected(owner, rows)
    size = np.bincount(position)
    length = np.bincount(labels, weights=size).astype(np.int64)
    ordered = np.lexsort((first, labels))
    chunk = labels.copy()
    # Only split exceptional shared-drawing clusters. Allow a single owner to
    # exceed the soft limit as in the pinned implementation.
    for cid in np.flatnonzero(length > limit):
        idx = ordered[labels[ordered] == cid]
        batch = census.blocks(size[idx], limit)
        chunk[idx] = chunk.max() + 1 + batch
    _, unit = np.unique(chunk, return_inverse=True)
    head = unit[position]
    width = np.bincount(head)
    mass = np.bincount(head, weights=cost).astype(np.int64)
    assignment = census.balance(mass, workers)
    out = []
    for worker in range(workers):
        units = np.flatnonzero(assignment == worker)
        if not units.size:
            out.append([])
            continue
        batch = census.blocks(width[units], limit)
        by_unit = np.full(len(width), -1, np.int64)
        by_unit[units] = batch
        by_instance = by_unit[head]
        order = np.argsort(by_instance, kind="stable")
        cut = np.searchsorted(by_instance[order], np.arange(batch[-1] + 2))
        out.append([order[a:b] for a, b in zip(cut[:-1], cut[1:], strict=True)])
    return out


def width_order(atoms):
    """Store-key -> graph rank for use as a sorting key. Preserve store order within bins."""
    if atoms.ndim != 1 or (atoms <= 0).any():
        raise ValueError("invalid atom sizes")
    classes = np.frexp(atoms + 1)[1].clip(6)
    return np.argsort(np.argsort(classes, kind="stable"))


def grouped(g):
    """Relabel dense graph IDs for sorting in the simulator, without changing chemistry."""
    rank = width_order(g.atoms)
    key = np.argsort(rank)
    result = replace(
        g,
        rows=rank[g.rows],
        atoms=g.atoms[key],
        fragments=g.fragments[key],
        formulas=g.formulas[key],
        bonds=g.bonds[key],
        heavy=g.heavy[key],
    )
    require(np.array_equal(key[result.rows], g.rows), "unrecoverable key permutation")
    return result


def check(geometry, plan):
    owner = geometry.owner[geometry.ids]
    total = len(owner)
    unroll = [part for worker in plan for part in worker]
    require(np.array_equal(np.sort(np.concatenate(unroll)), np.arange(total)), "changed roster")
    seen = np.zeros(int(owner.max()) + 1, bool)
    for part in unroll:
        keys = np.unique(owner[part])
        require(len(part) <= census.BUDGET or len(keys) == 1, "oversize assignment")
        require(not seen[keys].any(), "split owner")
        seen[keys] = True


def measure(g):
    costs = {}
    timing = {}
    for n in (1, 2):
        begin = perf_counter()
        plan = coalesce(g.owner[g.ids], g.rows, g.fragments[g.rows], workers=n)
        timing[n] = (perf_counter() - begin) * 1e3
        check(g, plan)
        rank = grouped(g)
        baseline = list(g.groups("single" if n == 1 else "count"))
        variants = {}
        for name, geometry, split in (
            ("width", rank, baseline),
            ("component", g, plan),
            ("component_width", rank, plan),
        ):
            devices = [geometry.evaluate(chunks, "current") for chunks in split]
            require(sum(d["pairs"] for d in devices) == g.fragments[g.rows].sum(), "work changed")
            variants[name] = devices
        costs[n] = variants
    return dict(layout=costs, dispatch_ms=timing)


def run():
    from casmi.molstore import mol_cache
    from casmi.usage import process

    previous = json.loads(source.grid.checked(census.OUT / "report.json", CENSUS).read_bytes())
    require(
        digest(Path(census.__file__)) == previous["source"]
        and digest(Path(source.__file__)) == previous["inputs"]
        and census.check_source() == previous["kernel"],
        "planning source differs from census",
    )
    cache = mol_cache()
    meta = receipt(source.domains.ROOT, source.slates.PHYSICS)
    require(not cache.computed and cache.root.name == meta["store"], "store changed")
    out = dict(source=digest(Path(__file__)), census=CENSUS)
    for name, table in (
        ("direct", source.direct()),
        ("visible_41", source.visible(cache)),
        ("local", source.local()),
    ):
        g = census.Geometry.build(table, cache)
        require(g.population() == previous[name]["population"], "different evidence")
        if name == "visible_41":
            require(table["proof"] == census.VISIBLE_KEYS, "visible drawing drift")
        data = out[name] = measure(g)
        print(name, data["dispatch_ms"], process(), flush=True)
    path = census.OUT / "plan.json"
    with path.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
    print(digest(path), process())


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        run()
    print(usage.report())
