"""Acquisition-only wire readers and registered fragment bindings for frozen F."""

from __future__ import annotations

from dataclasses import replace

import torch

from casmi.one import fdata

SHAPES = tuple(replace(shape, edges=0, peaks=0) for shape in fdata.SHAPES)


def predict_items(model, batch):
    logp, mz, _ = model.f.items(model.states(batch), batch)
    return logp, mz


def select_items(logp, mz, valid, top_items, k):
    from casmi.aligned.synth import select_ions

    size = len(logp)
    slot = torch.arange(size, device=logp.device)
    owner = torch.where(valid, slot, size)
    return select_ions(logp.float(), mz.double(), owner, size, top_items, k)[:2]


def graph_readers(model, used, device, *, predict=predict_items):
    from casmi.cuda_graph import GraphedForward, StaticBatch

    pool = torch.cuda.graph_pool_handle()

    def forward(wire):
        return predict(model, fdata.on_device(wire))

    return {
        bucket: GraphedForward(
            model, forward, StaticBatch(fdata.wire_of(SHAPES[bucket]), device),
            torch.bfloat16, pool=lambda: pool,
        )
        for bucket in used
    }


def prepare_fragments(pack, rows, path, workers):
    """Resolve prior drawings once into the shared fragment store."""
    import hashlib
    import json
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np
    import polars as pl

    from casmi.aligned.synth import prior_graph_rows
    from casmi.e2s.isomers import STORE
    from casmi.molstore import mol_cache
    from casmi.one.fread import graph_supported
    from casmi.structure.graph import HeapStrings, graph_cache

    rows = np.unique(np.asarray(rows, np.int64))
    if path.exists():
        graph, fragment = load_fragment_plan(path, pack, rows)
        return {"prior_rows": len(rows), "distinct_drawings": len(np.unique(graph[fragment >= 0])),
                "bound": int((fragment >= 0).sum()), "reused": True}
    graph = prior_graph_rows(pack, rows)
    drawn = graph_cache()
    manifest = json.loads((drawn.root / "database.json").read_text())
    isomers = json.loads((STORE / "meta.json").read_text())
    if manifest["store_build"] != isomers["build"]:
        raise ValueError("the drawn-graph prefix belongs to a different isomer store")
    want = np.flatnonzero(graph >= 0)
    want = want[graph_supported(drawn.columns(), graph[want])]
    ids, offset = np.unique(graph[want], return_inverse=True)
    heap = HeapStrings(np.load(STORE / "smiles_heap.npy", mmap_mode="r"), np.load(STORE / "smiles_off.npy", mmap_mode="r"))
    if len(ids) and (ids[-1] >= manifest["rows"] or ids[-1] >= len(heap)):
        raise ValueError("a prior drawing is outside the isomer-store prefix")
    fragments = mol_cache()
    fragment = np.full(len(rows), -1, np.int64)
    before = len(fragments)
    names = pl.Series("smiles", [heap[i] for i in ids], dtype=pl.String)
    if len(names):
        fragment[want] = fragments.rows(names, workers=max(1, min(workers, 8)), chunk=128)[offset]
    path.parent.mkdir(parents=True, exist_ok=True)
    pack_digest = hashlib.sha256((pack / "build.json").read_bytes()).hexdigest()
    with TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) as staging:
        temp = Path(staging) / "plan.npz"
        np.savez(temp, row=rows, graph=graph, fragment=fragment, pack=str(pack.resolve()), pack_digest=pack_digest,
                 graph_generation=drawn.generation(), fragment_generation=fragments.generation())
        try:
            os.link(temp, path)
        except FileExistsError:
            load_fragment_plan(path, pack, rows)
    return {"prior_rows": len(rows), "distinct_drawings": len(ids), "bound": len(want),
            "fragment_rows_before": before, "fragment_rows_after": len(fragments)}


def load_fragment_plan(path, pack, rows):
    import hashlib

    import numpy as np

    from casmi.molstore import mol_cache
    from casmi.one.fread_runtime import instance_arrays
    from casmi.structure.graph import graph_cache

    binding = {
        "pack": str(pack.resolve()),
        "pack_digest": hashlib.sha256((pack / "build.json").read_bytes()).hexdigest(),
        "graph_generation": graph_cache().generation(),
        "fragment_generation": mol_cache().generation(),
    }
    wanted, graph, fragment, *metadata = instance_arrays(path, "row", "graph", "fragment", *binding)
    for (key, value), stored in zip(binding.items(), metadata, strict=True):
        if stored.item() != value:
            raise ValueError(f"fragment plan {path} has a different {key}")
    if not np.array_equal(rows, wanted):
        raise ValueError(f"fragment plan {path} was built for different prior rows")
    return np.asarray(graph), np.asarray(fragment)
