"""Replay the reachable lattice on the exact H1 K512 drawing and acquisition slate."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.forward.model import ForwardConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.lattice_reachability import ReachableLatticePhysics, cut_distribution
from casmi.specworld.training import training_device
from casmi.specworld.union_metrics import paired_report
from scripts.fwd_gap.fit_eval import GUARD
from scripts.specworld import lattice_h1_k512 as fixed
from scripts.specworld import score_union_physics_v5 as native
from scripts.specworld.lattice_batches import LatticeTape, ScanConditions
from scripts.specworld.lattice_capacity import rebucket_replay
from scripts.specworld.lattice_reach_tape import CutCache, ReachTape, write_cut_tape
from scripts.specworld.train_lattice_reach import checked_reachable_endpoint
from scripts.specworld.train_physics_v6 import read_tape, reader_for


def fixed_inputs(data, slate):
    request_path, request, _, binding, v5 = fixed.sources(data)
    offers, cells = slate / "offers.parquet", slate / "cells.npy"
    binding |= {"offers": receipt.file_digest(offers), "cells": receipt.file_digest(cells)}
    tape = LatticeTape(slate / "tape", binding)
    slate_rows = pl.read_parquet(offers)
    mapping = np.load(cells, allow_pickle=False)
    if len(slate_rows) != fixed.OFFERS or len(mapping) != fixed.PAIRS:
        raise ValueError("K512 replay differs from the frozen proposal and physical scan scope")
    return request_path, request, tape, slate_rows, mapping, v5


def prepare(args):
    path, request, tape, offers, cells, _ = fixed_inputs(args.data, args.slate)
    store, store_binding = native._packed_store(path.parent, request["packed_graph"])
    bridge = pl.read_parquet(native._signed(path.parent, request["drawing_map"]))
    identity = offers.join(bridge, on=native.DRAWING, how="left", validate="m:1", maintain_order="left")
    if identity["packed_row"].null_count() or store_binding != request["counts"]["graph"]:
        raise ValueError("K512 drawing bridge changed the physical support")
    conditions = ScanConditions.from_adducts(tape.adducts)

    @lru_cache(maxsize=512)
    def lookup(row, adduct):
        # The signed slate uses a GatheredStore over the append-only cache.
        packed = store.copy(np.array([row], dtype=np.int64))
        formulas = packed["formulas"]
        upper = formulas[-1] * conditions.multiplicity[adduct]
        lower = conditions.lower[adduct, conditions.valid[adduct]]
        return cut_distribution(formulas, packed["frag_formula"], packed["frag_cuts"], upper, lower)

    context = SimpleNamespace(lookup=lookup)
    cache = SimpleNamespace(project=lambda vals, rows, n: CutCache.project(context, vals, rows, n))
    return write_cut_tape(tape, args.out, cache, identity["packed_row"].to_numpy()[cells],
                          tape.binding, args.workers)


def score(args):
    _, _, base, offers, cells, _ = fixed_inputs(args.data, args.slate)
    saved = checked_reachable_endpoint(args.run, args.data / GUARD)
    config = saved["config"]
    if tuple(config["adducts"]) != base.adducts:
        raise ValueError("H1 K512 and the reachable checkpoint differ in adduct vocabulary")
    rebucket_replay({"h1-k512": base})
    tape = ReachTape(base, args.cut)
    device = training_device()
    model = ReachableLatticePhysics(ForwardConfig(**config["model"]), n_carriers=config["carriers"]).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    ll, _ = read_tape(tape, reader_for(model, tape, device), args.workers, device=device)
    if len(ll) != len(cells):
        raise ValueError("K512 scorer omitted a physical pair")
    args.out.mkdir(parents=True)
    scores = args.out / "scores.parquet"
    offers.with_columns(pl.Series("score", np.bincount(cells, ll, minlength=len(offers)))).write_parquet(scores)
    manifest = {"scores": receipt.file_digest(scores), "projection": tape.digest,
                "checkpoint": receipt.file_digest(args.run / "ema_fixed.pt")}
    receipt.write(args.out / "manifest.json", manifest)
    return manifest


def evaluate(args):
    _, _, _, offers, _, baseline = fixed_inputs(args.data, args.slate)
    seal = json.loads((args.cut / "manifest.json").read_text())
    scores = pl.read_parquet(require_digest(args.cut / "scores.parquet", seal["scores"]))
    if not offers.equals(scores.select(offers.columns)):
        raise ValueError("K512 scoring changed the original offered drawings")
    truth = require_digest(check_unsealed(args.data / native.H1_QUERY_ROOT.parent / "truth/queries.parquet"), {
        "bytes": 58_732, "sha256": "24e82f08542defe36c87f8f55d5087ef4a0c2ebf400d93026c217f36d744bbfd",
    })
    queries = pl.scan_parquet(truth).filter(panel="h1-k128").collect()
    if len(queries) != 154:
        raise ValueError("K512 labelled roster changed")
    v5 = pl.read_parquet(baseline)
    report = paired_report(queries, scores.select(*native.KEY, "score"),
                           {"v5": v5.select(*native.KEY, score=pl.col("right_physics_v5"))}, draws=5000)
    result = {"report": report, "score": receipt.file_digest(args.cut / "manifest.json"),
              "v5_scores": receipt.file_digest(baseline), "truth": receipt.file_digest(truth)}
    receipt.write(args.out, result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "score", "evaluate"))
    cli.add_argument("--data", type=Path, default=Path("data"))
    for name in ("slate", "cut", "run", "out"):
        cli.add_argument("--" + name, type=Path, required=name in ("slate", "out"))
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = cli.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, check_unsealed(v))
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.phase == "score" and not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("reachable lattice replay requires mlq and gpuscope")
    proof = args.data / native.H1_ROOT / "physics-v5/device-rebind.json"
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(proof)))
    result = {"prepare": prepare, "score": score, "evaluate": evaluate}[args.phase](args)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
