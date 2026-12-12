"""Reconstruct only shifted broad support counts for an equal-opportunity control.

Accepts the two released development projections. The score issuer consumes
these per-mark counts for a sensitivity comparison, never for model fitting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import observed_ion_tail_issue as observations
from scripts.discovery import observed_tail_power_issue as source
from scripts.discovery import prospective_contrast_shadow as shadow
from scripts.discovery.prospective_frame import require, sha

incidence = shadow.incidence
pages = incidence.pages
tail = observations.tail
ROOT = Path("data/tmp/discovery_prospective_probes_20261212")
N = {"history": 845, "prospective": 1438}
BOUND = dict(allow_training=False, allow_promotion=False, allow_protected_comparison=False)
sha_array = source.data.sha


def provenance():
    return dict(
        **BOUND,
        role="two exposed development projections",
        writer=sha(__file__),
        readers={
            m.__name__: sha(m.__file__)
            for m in (
                shadow,
                incidence,
                pages,
                pages.pages,
                pages.pages.paired,
                pages.pages.modal,
                tail,
                observations,
                source,
                source.inputs,
                source.resolve,
                source.dual,
            )
        },
        raw=observations.binding(),
        inputs=pages.binding(),
        projection=source.inputs.release.PIN,
        shift=shadow.OFFSET,
    )


def roots(role):
    require(role in N, "development role required")
    v = source.resolve.load(role)["products"]
    two = source.dual.load(role, "products", bridge=v)
    inc = source.pages.load(role, v, two)
    t, batch, owners = observations.observed(role)
    require(
        len(owners) == N[role]
        and np.array_equal(owners, v.source.owners)
        and v.source.index.shape == (len(owners), 128)
        and np.array_equal(v.index[inc.origin], inc.bridge.index)
        and np.array_equal(v.restore(v.index), v.source.index)
        and np.array_equal(inc.base_occurrences, t.retained[v.owner]),
        "changed menu or acquisition",
    )
    return v, two, inc, t, batch


def projection(v, inc, t, batch):
    owner, ids = tail.pages(t)
    limits = np.searchsorted(owner, np.arange(len(v.source.index) + 1)).astype(np.int32)
    page = limits[v.owner[inc.origin]] + inc.ordinal - 1
    require(
        np.all((page >= 0) & (page < len(ids)))
        and np.array_equal(inc.occurrences, ids[page])
        and np.array_equal(v.owner[inc.origin], owner[page]),
        "crossed physical pages",
    )
    observed = tail.decode(batch, t, ids, owner)
    require(np.array_equal(observed[page, :, :6], inc.bridge.values[:, :, :6]), "changed measured peaks")
    return (
        pages.pages.Plan(observed, ids, inc.origin, page, inc.ordinal, inc.bridge.index, inc.channel),
        limits,
        owner,
    )


def counts(table):
    result = np.empty((len(table), 96), np.uint8)
    require(table.shape[1:] == (128, 2, 12) and table.dtype == np.uint8, "invalid mark shape")
    for lo in range(0, len(table), 256):
        s = slice(lo, lo + 256)
        union = table[s, :, 0] | table[s, :, 1]
        result[s] = np.unpackbits(union, axis=2, bitorder="little").sum(axis=1, dtype=np.uint8)
    return result


def physical(v, axis, owner, parts):
    grid = np.zeros((len(owner), 128, 2, 12), np.uint8)
    valid = np.zeros((len(owner), 128), np.uint8)
    event_count = np.zeros(2, np.int64)
    start = process_time()
    for s, first, second, _ in parts:
        for k, (off, hits, _) in enumerate((first, second)):
            incidence._pack(
                grid, valid, axis.index[s], axis.origin[s], v.position, axis.page[s], off, hits, k
            )
            event_count[k] += len(hits)
        if s.start == 0:
            print("First block", s.stop, event_count, process_time() - start, usage.process(), flush=True)
    require(np.array_equal(valid != 0, v.source.index[owner] > 0), "missing or repeated physical eligibility")
    return counts(grid), dict(events=event_count.tolist(), cpu_s=process_time() - start)


def axes(v, axis):
    return dict(
        owners=sha_array(v.source.owners),
        rows=sha_array(v.source.sid[v.source.index]),
        groups=sha_array(v.source.groups),
        occurrences=sha_array(axis.occurrences),
        channels=sha_array(axis.channel),
    )


def run(scope, role):
    root = ROOT / ("density_" + role)
    require(role in N and not root.exists(), "invalid or repeated observation")
    proof = provenance()
    ROOT.mkdir(exist_ok=True)
    v, two, inc, t, b = roots(role)
    axis, _, owner = projection(v, inc, t, b)
    print("Physical input", role, len(owner), len(axis.index), usage.process(), flush=True)
    meta = dict(flags=inc.flags, occurrences=inc.occurrences)
    record = {}
    arrays = {}
    for key, sign in (("positive", 1), ("negative", -1)):
        moved, eligible = shadow.shift(axis, t, b, sign * shadow.OFFSET)
        require("eligible" not in arrays or np.array_equal(eligible, arrays["eligible"]), "unmatched shift")
        arrays["eligible"] = eligible
        arrays[key], record[key] = physical(v, moved, owner, pages._parts(v, two, moved, meta))
        print(key, record[key], usage.process(), flush=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        path = out / "density.npz"
        np.savez(path, **arrays)
        doc = dict(
            binding=proof,
            role=role,
            axes=axes(v, axis),
            counts=record,
            data=sha(path),
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(proof == provenance() and not root.exists() and not root.is_symlink(), "changed release")
        out.rename(root)
    print(role, sha(root / "receipt.json"), doc["process"], doc["scope"])


def load(role, pin, v, axis):
    require(role in N, "invalid exposure role")
    root = ROOT / ("density_" + role)
    receipt = root / "receipt.json"
    require(sha(receipt) == pin, "changed opportunity receipt")
    doc = json.loads(receipt.read_bytes())
    file = root / "density.npz"
    require(
        doc["role"] == role
        and doc["binding"] == provenance()
        and axes(v, axis) == doc["axes"]
        and sha(file) == doc["data"],
        "different mark coordinates",
    )
    with np.load(file, allow_pickle=False) as z:
        return z["eligible"], z["positive"], z["negative"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=N)
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(scope, args.role)
