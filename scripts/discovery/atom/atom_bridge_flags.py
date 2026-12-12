"""Audit native ring-vs-connectivity exceptions on W1 literals, with no labels or score access."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import graph_records, usage
from casmi.structure import graph
from casmi.structure.featurise import _rows
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_context_build as packed
from scripts.discovery import retrieval_v13
from scripts.discovery.refit_model_data import require, sha


def audit():
    root = build.graphs.ROOT / "w1"
    doc = build.read_receipt(root / "receipt.json", build.graphs.PINS["w1"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        ao, bo, a, b = build.native(pool, root, doc)
    keep = np.zeros(len(b), np.bool_)
    count = np.zeros(len(ao), np.int32)
    changed = np.zeros(len(ao) - 1, np.int32)
    build.topology(0, len(changed), ao, bo, b, keep, count, changed)
    ids = np.flatnonzero(changed)
    owners, slots, names, loc = retrieval_v13.axes()
    receipt = build.read_receipt(retrieval_v13.PACK / "receipt.json", doc["source"]["archive"])
    require(
        sha(names.to_numpy().astype("S")) == receipt["binding"]["names"], "changed literal graph ordering"
    )
    query = names.gather(ids - 1)
    cache = graph.graph_cache()
    rows = _rows(query, cache.found(query))
    inverse = graph_records.graph_cache()
    alt = _rows(query, inverse.found(query))
    raw = cache.columns()
    data, _, off = inverse.arrays()
    touched = np.isin(loc + 1, ids)
    print(
        "changed",
        len(ids),
        "edges",
        changed.sum(),
        "positions",
        touched.sum(),
        "owners",
        np.unique(slots["owner"].to_numpy()[touched]).tolist(),
    )
    for i, row, other, name in zip(ids, rows, alt, query, strict=True):
        if row < 0:
            require(other >= 0, "missing provenance")
            x, y, z = graph._molgraph_record(data, off, other)
        else:
            cols = packed.drawings.gather(raw, np.array([row]))
            x, y, z = cols["atom"], cols["bond"], cols["bond_feat"]
        atom, bond, _, _ = packed.encode(np.array([0, len(x)]), x, np.array([0, len(y)]), y, z)
        require(
            np.array_equal(atom, a[ao[i] : ao[i + 1]]) and np.array_equal(bond, b[bo[i] : bo[i + 1]]),
            "different stored chemistry",
        )
        mismatch = keep[bo[i] : bo[i + 1]] != (bond >> 16 <= 8)
        print(
            int(i),
            int(row),
            int(other),
            name,
            [(int(w & 255), int(w >> 8 & 255), int(w >> 16)) for w in bond[mismatch]],
        )
    print(
        "fallback",
        int((rows < 0).sum()),
        "common",
        int(((rows >= 0) & (rows < packed.native.PHYSICAL)).sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        audit()
    print(usage.process(), scope.report())
