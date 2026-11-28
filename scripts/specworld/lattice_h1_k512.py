"""Score the pass-11-equivalent lattice EMA on the signed H1 K512 v5 slate."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.specworld.data import check_unsealed
from scripts.specworld import score_union_physics_v5 as native

OFFERS = 38_814
PAIRS = 576_125


def sources(data):
    root = data / native.H1_ROOT / "physics-v5/h1-native"
    baseline = check_unsealed(root / "score/manifest.json")
    release = json.loads(baseline.read_text())
    request_path = require_digest(check_unsealed(root / "counted/request.json"), release["request"])
    request = json.loads(request_path.read_text())
    if (release["format"], release["checkpoint_scope"], release["candidates"], release["pairs"],
        request["format"], request["checkpoint_scope"]) != (
            native.SCORE_FORMAT, native.H1_SCOPE, OFFERS, PAIRS, native.FORMAT, native.H1_SCOPE):
        raise ValueError("expected the original complete H1 K512 replay")
    v5 = require_digest(check_unsealed(baseline.with_name("scores.parquet")), release["outputs"]["scores"])
    binding = {"role": "held", "v5_request": release["request"], "v5_scores": receipt.file_digest(v5)}
    return request_path, request, release, binding, v5


def prepare(data, out, workers):
    from casmi.e2s.kpack import Costs, PackedSpectra, RaggedCollator, RaggedShape, pack_instances
    from scripts.specworld.lattice_batches import project_native, write_stage

    request_path, request, release, binding, v5 = sources(data)
    root = request_path.parent
    h1 = native._h1_sources(data)
    prepared = json.loads(native._signed(root, request["prepared"]).read_text())
    if (prepared["format"] != native.H1_PREPARED
            or request["spectrum_stamps"] != h1["spectrum_stamps"]
            or any(request[k] != prepared[k] for k in ("slate", "drawing_map", "packed_graph"))
            or native._signed(root, request["peak_manifest"]) != h1["peak_manifest"]):
        raise ValueError("H1 K512 request changed the original physical inputs")
    slate, bridge, views = native._h1_tables(h1)
    slate_path = native._signed(root, request["slate"])
    drawing = pl.read_parquet(native._signed(root, request["drawing_map"]))
    identity = [*native.KEY, "isomer_row"]
    if (not slate.equals(pl.read_parquet(slate_path))
            or not bridge.equals(drawing.select(native.DRAWING))
            or not slate.select(identity).equals(pl.read_parquet(v5, columns=identity))):
        raise ValueError("H1 K512 drawing identity differs between endpoints")
    store, graph_binding = native._packed_store(root, request["packed_graph"])
    counts = native.CountedPairs.open(root, request["counts"])
    if (graph_binding != request["counts"]["graph"]
            or h1["spectrum_stamps"] != request["counts"]["spectra"]):
        raise ValueError("H1 K512 pair index differs from the graph or spectrum generation")
    peak_manifest = h1["peak_manifest"]
    spectra_path = check_unsealed(Path(json.loads(peak_manifest.read_text())["packed_path"]))
    sidecar = native._open_h1_peak_sidecar(peak_manifest, spectra_path)
    spectra = PackedSpectra.load(spectra_path)
    shape = replace(RaggedShape(**release["shape"]), spectra=513)
    collate = RaggedCollator(store, spectra, shape)
    tiles, cells = [], []
    offer_offset = 0
    for block in native.bounded_chunks(slate_path, drawing, views):
        mol, scan, cell, wrong = native.pair_instances(block)
        if wrong.any():
            raise ValueError("expected the signed right-view roster")
        order = native.h1_order(mol, scan)
        mol, scan = mol[order], scan[order]
        cell = cell[order] + offer_offset
        edges = counts.lookup(mol, scan)
        ends = pack_instances(Costs.of(store, spectra, mol, scan, edges=edges), shape)
        tiles.extend((mol[lo:hi], scan[lo:hi]) for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True))
        cells.append(cell)
        offer_offset += len(block)
    cell = np.concatenate(cells)
    if offer_offset != OFFERS or len(cell) != PAIRS or not np.bincount(cell, minlength=OFFERS).all():
        raise ValueError("projection omitted a signed H1 offer or acquisition")

    def project(i, cache):
        mol, scan = tiles[i]
        raw = collate(mol, scan)["buf"]
        return project_native(shape, collate.views(raw.numpy()), scan, sidecar, cache)

    out.mkdir(parents=True)
    offers = out / "offers.parquet"
    slate.select(identity).write_parquet(offers)
    cells_path = out / "cells.npy"
    np.save(cells_path, cell, allow_pickle=False)
    binding |= {"offers": receipt.file_digest(offers), "cells": receipt.file_digest(cells_path)}
    return write_stage(out / "tape", range(len(tiles)), project, request["counts"]["adducts"],
                       binding, workers, buckets=4)


def score(data, prepared, run, out, workers):
    import torch

    from casmi.specworld.training import training_device
    from scripts.fwd_gap.fit_eval import GUARD
    from scripts.specworld.lattice_batches import LatticeTape
    from scripts.specworld.lattice_capacity import rebucket_replay
    from scripts.specworld.train_physics_v6 import checked_endpoint, model_for, read_tape, reader_for

    _, _, _, binding, _ = sources(data)
    offers, cells_path = prepared / "offers.parquet", prepared / "cells.npy"
    binding |= {"offers": receipt.file_digest(offers), "cells": receipt.file_digest(cells_path)}
    tape = LatticeTape(prepared / "tape", binding)
    tape.full_order(len(tape))
    saved, endpoint = checked_endpoint(run, data / GUARD)
    if tuple(saved["config"]["adducts"]) != tape.adducts or (
        saved["config"]["carriers"] != tape.shapes[0].carriers
    ):
        raise ValueError("released endpoint and H1 K512 carrier vocabulary differ")
    device = training_device()
    model = model_for(saved["config"]).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    capacity = rebucket_replay({"h1-k512": tape})["h1-k512"]
    with usage.Scope() as scope:
        values = read_tape(tape, reader_for(model, tape, device), workers, device=device)
    cells = np.load(cells_path, allow_pickle=False)
    counts = np.bincount(cells, minlength=OFFERS)
    if values.shape != (2, PAIRS) or len(cells) != PAIRS or len(counts) != OFFERS or not counts.all():
        raise ValueError("H1 K512 score rows differ from the signed physical pairs")
    rows = pl.read_parquet(offers)
    out.mkdir(parents=True)
    output = out / "scores.parquet"
    rows.with_columns(pl.Series("right_physics_v6", np.bincount(cells, values[0]))).write_parquet(output)
    manifest = {"binding": binding, "projection": tape.digest, "checkpoint": endpoint["checkpoint"],
                "scores": receipt.file_digest(output), "scope": scope.report(), "capacity": capacity,
                "vram_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                "source": receipt.file_digest(Path(__file__))}
    receipt.write(out / "manifest.json", manifest)
    return manifest


def evaluate(data, scored, out):
    from casmi.specworld.union_metrics import paired_report

    _, _, _, binding, v5 = sources(data)
    manifest = json.loads(check_unsealed(scored / "manifest.json").read_text())
    if any(manifest["binding"][k] != value for k, value in binding.items()):
        raise ValueError("v6 scores were issued against a different v5 slate")
    v6 = pl.read_parquet(require_digest(check_unsealed(scored / "scores.parquet"), manifest["scores"]))
    v5 = pl.read_parquet(v5)
    identity = [*native.KEY, "isomer_row"]
    if len(v6) != OFFERS or not v6.select(identity).equals(v5.select(identity)):
        raise ValueError("the exact offered drawings differ between scores")
    truth = require_digest(check_unsealed(data / native.H1_QUERY_ROOT.parent / "truth/queries.parquet"), {
        "bytes": 58_732, "sha256": "24e82f08542defe36c87f8f55d5087ef4a0c2ebf400d93026c217f36d744bbfd",
    })
    queries = pl.scan_parquet(truth).filter(pl.col("panel") == "h1-k128").collect()
    if len(queries) != 154 or sorted(queries["qid"].to_list()) != sorted(set(v6["qid"])):
        raise ValueError("truth roster differs from the signed H1 queries")
    report = paired_report(
        queries, v6.select(*native.KEY, score=pl.col("right_physics_v6")),
        {"v5": v5.select(*native.KEY, score=pl.col("right_physics_v5"))}, draws=5000,
    )
    metrics = report["plain"]["metrics"]
    if (not np.isclose(metrics["v5_mrr25"]["estimate"], .5757975159760873, rtol=0, atol=1e-12)
            or metrics["v5_proposal_delta_mrr25"]["estimate"] != 0):
        raise ValueError("comparison does not reproduce the archived fixed-slate control")
    result = {"report": report, "score": receipt.file_digest(scored / "manifest.json"),
              "v5_scores": binding["v5_scores"], "truth": receipt.file_digest(truth)}
    receipt.write(out, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "score", "evaluate"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--prepared", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = p.parse_args()
    data, out = map(check_unsealed, (args.data, args.out))
    if out.exists():
        raise FileExistsError(out)
    if args.phase == "prepare":
        result = prepare(data, out, args.workers)
    elif args.phase == "score":
        if not os.getenv("MLQ_JOB_ID"):
            raise RuntimeError("H1 K512 CUDA replay requires mlq and gpuscope")
        result = score(data, check_unsealed(args.prepared), check_unsealed(args.run), out, args.workers)
    else:
        result = evaluate(data, check_unsealed(args.prepared), out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
