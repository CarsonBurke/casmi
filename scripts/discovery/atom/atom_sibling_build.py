"""Derive only the K1 and K2 coordinates missing for FIT sibling graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_sibling_store as store
from scripts.discovery import atom_two_build as make
from scripts.discovery import atom_two_oracle as oracle
from scripts.discovery.refit_model_data import digest, require

build = make.build


def coordinates(pool, graph):
    native = graph.atom_off, graph.bond_off, graph.atom, graph.bond
    n = len(graph.atom_off) - 1
    require(
        n >= 2
        and len(graph.bond_off) == n + 1
        and graph.index.shape == (store.ROWS, store.EXTRA)
        and graph.atom_off[0] == graph.atom_off[1] == graph.bond_off[0] == graph.bond_off[1] == 0
        and graph.atom_off[-1] == len(graph.atom)
        and graph.bond_off[-1] == len(graph.bond)
        and all(x.dtype == np.int32 and x.flags.c_contiguous for x in (*native, graph.index))
        and graph.index.min() >= 0
        and graph.index.max() < n,
        "invalid sibling graph",
    )
    counts = np.diff(graph.atom_off[1:])
    bonds = np.diff(graph.bond_off[1:])
    require(
        counts.min() > 0
        and counts.max() <= 128
        and (bonds >= counts - 1).all()
        and (bonds <= 2 * counts).all()
        and (np.bincount(graph.index.ravel(), minlength=n)[1:] > 0).all(),
        "invalid or unused drawing",
    )
    for x in native:
        x.setflags(write=False)
    lookup = np.full(n, -1, np.int32)
    first = build.generate(pool, native, build.empty(), lookup)
    bridge = first["offsets"], first["u"], first["v"]
    missing = tuple(
        np.empty(shape, dtype) for shape, dtype in [(0, "i4"), ((0, 24), "u1"), (0, "u1"), ((0, 2), "i4")]
    )
    for x in bridge + missing:
        x.setflags(write=False)
    second, stats = make.generate(pool, native, bridge, missing, lookup)
    require(
        first["total"][0] == 0
        and (first["total"][1:] > 0).all()
        and (first["mass"] > 0).all()
        and (second["prefix"] >= 0).all()
        and first["offsets"][1] == second["offsets"][1] == 0,
        "invalid coordinates",
    )
    ids = set(np.linspace(1, n - 1, 24, dtype=np.int32))
    ids.update(
        [
            np.diff(first["offsets"]).argmax(),
            np.diff(second["offsets"]).argmax(),
            second["layout"][:, 1].argmax(),
        ]
    )
    ids.discard(0)
    a, b = SimpleNamespace(**first), SimpleNamespace(**second)
    checks = [oracle.compare(native, a, b, d) for d in sorted(ids)]
    x, y, e = zip(*checks, strict=True)
    stats.update(
        held_deletions=len(ids),
        k1_pairs=sum(x),
        cyclic_products=sum(y),
        max_error=float(max(e)),
        places=int(np.count_nonzero(graph.index)),
        owners=int((graph.index > 0).any(1).sum()),
        max_atoms=int(counts.max()),
        max_bridges=int(np.diff(first["offsets"]).max()),
    )
    stats["bytes"] += sum(a.nbytes for a in first.values())
    return first, second, stats


def run(pin, pool, scope):
    root = store.ROOT
    doc = store.source(pin)
    graph = store.archive.load(store.SOURCE / "graphs.npz", doc["sha256"])
    first, second, stats = coordinates(pool, graph)
    print(stats, flush=True)
    root.mkdir(exist_ok=False)
    bridges = store.archive.save(root / "bridges.npz", **first)
    pairs = store.archive.save(root / "pairs.npz", **second)
    publish(scope, pin, bridges, pairs, stats)


def publish(scope, pin, bridges, pairs, stats):
    stats["bridge_count"] = stats.pop("bridges")
    store.archive.publish(
        store.ROOT / "receipt.json",
        scope,
        source=pin,
        base=store.binding(),
        program=digest(__file__),
        adapter=digest(store.__file__),
        bridge_code=digest(build.__file__),
        pair_code=digest(make.__file__),
        bridges=bridges,
        pairs=pairs,
        fit_only=True,
        allow_evaluation=False,
        allow_promotion=False,
        **stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        run(args.pin, pool, scope)
