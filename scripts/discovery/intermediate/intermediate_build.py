"""Seal the measured intermediate dictionary and candidate-side activation addresses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_two_store as two
from scripts.discovery import intermediate_graph as graph
from scripts.discovery import reaction_memory as memory
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_intermediate_unmixing_20261212")
native = memory.inventory.native
archive = memory.archive


def fit(pool):
    inputs, uid, ids, g, first, _, x = memory.data(pool)
    key = "fit"
    doc = two._proof(key, two.PINS[key], memory.inventory.PIN, memory.bridges.PINS[key])
    fields = dict(
        span=("<i2", (doc["bridges"],)),
        offsets=("<i4", (doc["drawings"] + 1,)),
        u=("u1", (doc["rows"],)),
        v=("u1", (doc["rows"],)),
        prefix=("<f4", (doc["rows"],)),
        layout=("<i4", (doc["drawings"], 2)),
        pairs=("<i2", (doc["addresses"],)),
    )

    def read(col):
        return native.read(two.ROOT / key, doc, col, *fields[col])

    second = tuple(pool.map(read, two.TwoTable._fields))
    b = memory.bridges._read(key, memory.bridges.PINS[key], memory.inventory.PIN)
    total = native.read(memory.bridges.ROOT / key, b, "total", "<f4", (doc["drawings"],))
    require(np.all(np.diff(second[1]) >= 0) and first[0][-1] == len(second[0]), "unmatched K2")
    return (
        inputs,
        uid[ids],
        g,
        (*first, total),
        second,
        x,
        dict(
            menu=memory.inventory.inputs.MENU,
            target=memory.inventory.inputs.TARGET,
            k2=two.PINS[key],
            physical=memory.physical.PINS[key],
            donor=digest(memory.__file__),
        ),
    )


def held(pool, key):
    from scripts.discovery import head_contest_two as head

    d = head.grade.load(key)
    x, ids, g, b, t = head.load(key, d)
    if key == "w1":
        root = native.graphs.ROOT / key
        doc = native.read_receipt(root / "receipt.json", native.graphs.PINS[key])
        bond, bo = pool.map(
            lambda k: native.read(root, doc, k, "<i4", (doc["counts"][k],)), ("bond", "bond_off")
        )
    else:
        bond, bo = g.bond, g.bond_off
    raw = g.atom_off, bo, g.atom, bond
    first = tuple(getattr(b, k) for k in memory.bridges.BridgeTable._fields)
    second = tuple(getattr(t, k) for k in two.TwoTable._fields)
    inputs = dict(rows=np.arange(len(ids)), owners=x.owners)
    require(
        (np.diff(bo) >= 0).all() and len(bo) == len(b.offsets) and len(ids) == len(x.owners), "wrong address"
    )
    return (
        inputs,
        np.where(d["valid"], ids, 0),
        raw,
        first,
        second,
        x,
        dict(prefix=head.grade.PINS[key], projection=digest(head.__file__)),
    )


def project(pool, scope, key):
    info, ids, g, first, second, x, parent = fit(pool) if key == "fit" else held(pool, key)
    peaks = x.owner_offsets, x.adduct, x.pmz, x.peak_off, x.mz, x.intensity
    ids = ids.astype(np.int32, copy=False)
    rows = info["rows"]
    require(ids.max() < len(first[-1]) and ids.min() >= 0 and ids.shape[0] == len(rows), "invalid drawing")
    for column in (*g, *first, *second, *peaks):
        column.setflags(write=False)
    print("ready", key, ids.shape, usage.process(), flush=True)

    def emit(a, b):
        raw = graph.extract(a, b, rows, ids, g, first, second, peaks)
        if len(raw) == 0:
            return raw
        order = np.lexsort(raw.T[::-1])
        raw = raw[order]
        return raw[np.r_[True, (raw[1:] != raw[:-1]).any(axis=1)]]

    times = {}
    pieces = []
    for low, high in ((0, 1), (1, min(2048, len(ids))), (2048, len(ids))):
        if high <= low:
            continue
        start = perf_counter()
        stride = max(1, min(256, (high - low) // (4 * grant())))
        pieces.extend(
            pool.map(lambda a, step=stride, stop=high: emit(a, min(a + step, stop)), range(low, high, stride))
        )
        times[str(high)] = [perf_counter() - start, sum(map(len, pieces))]
        print("profile", high, times[str(high)], usage.process(), flush=True)
    owner, slot, peak, signature = np.concatenate(pieces).T
    del pieces
    scan = np.searchsorted(x.peak_off, peak, side="right") - 1
    require(
        ((x.owner_offsets[rows[owner]] <= scan) & (scan < x.owner_offsets[rows[owner] + 1])).all(),
        "crossed owner",
    )
    ROOT.mkdir(exist_ok=True)
    payload = archive.save(
        ROOT / (key + ".npz"),
        **info,
        owner=owner.astype(np.int32),
        slot=slot.astype(np.uint8),
        peak=peak.astype(np.int32),
        signature=signature,
        scan=scan.astype(np.int32),
        polarity=(x.adduct[scan] == 6),
        mass=x.mz[peak],
        strength=x.intensity[peak],
    )
    archive.publish(
        ROOT / (key + ".json"),
        scope,
        payload=payload,
        program=digest(__file__),
        kernel=digest(graph.__file__),
        parents=parent,
        times=times,
        role=key,
        owners=sha(x.owners[rows]),
        shape=ids.shape,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("fit", "w1", "h1", "np500"))
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        project(pool, scope, p.parse_args().panel)
