"""Checkpoint-selection manifest for forward models with e180 cells (CPU; queue through mlq).

FCP's frozen np/pub C2/C3 development queries and rows (`data/tmp/fcp`) plus a seeded sample of e180 C2/C3
queries from the retrieval-forward report set (`casmi.forward.rag_eval`, every e180 query's same-formula W1
rows, metric keys, no truth insertion, W1 order as tie-break). e180 counts as first-class: the hidden test is
largely obscure synthetic e180-like truths (docs/history/lb-forensics-2026-11-09.md). The sampled e180
queries are used for selection, so standalone reports should also read e180 without them (`sample.parquet`).

Batches are collated with the per-peak spectrum features (`casmi.forward.data.peak_features`), which models
with the fwd-v2 gate ignore, so one manifest ranks both. The equal-cell macro covers all six cells.

    mlq submit --max-parallel-runs 2 -- .venv/bin/python -m casmi.studies.fgate_dev
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
from torch.utils.data import DataLoader

from casmi.chem import metric_key
from casmi.config import apply_overrides
from casmi.forward.data import item_costs
from casmi.forward.ranking import ROOT, sha256
from casmi.forward.score import PackedItems, candidate_store
from casmi.forward.train import TrainConfig, fit_batch_shape, make_collator
from casmi.spectra import SpectrumStore

FCP = ROOT / "data/tmp/fcp"
REPORT = ROOT / "data/tmp/ragfwd_20261108/eval"
CELLS = ("npC2", "npC3", "pubC2", "pubC3", "e180C2", "e180C3")
COLLATION_FIELDS = ("spectra_per_mol", "row_len", "chunk_len", "edges_per_peak", "max_peaks", "intensity_power")
COLUMNS = ["qid", "ik14", "smiles", "formula", "metric_key"]


def portable(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def e180_sample(per_cell: int, seed: int) -> pl.DataFrame:
    queries = pl.read_parquet(REPORT / "report_queries.parquet").filter(pl.col("pool") == "e180").sort("qid")
    rng = np.random.default_rng(seed)
    picked = [rng.choice(group["qid"].to_numpy(), per_cell, replace=False)
              for _, group in queries.group_by("cell", maintain_order=True)]
    return queries.filter(pl.col("qid").is_in(np.concatenate(picked).tolist()))


def audit(sample: pl.DataFrame, cfg: TrainConfig, spectra: SpectrumStore, workers: int) -> dict:
    """The sampled truths are training-excluded, as molecules, acquisitions and metric-equivalent structures."""
    excluded = set(np.load(ROOT / cfg.splits / "train_excluded_mols.npy").tolist())
    excluded_spectra = set(np.load(ROOT / cfg.splits / "train_excluded_spectra.npy").tolist())
    if not set(sample["mol_id"]).issubset(excluded):
        raise ValueError("an e180 dev truth is not training-excluded")
    acquisitions = sample["spectra"].explode().to_numpy()
    if not (np.isin(acquisitions, list(excluded_spectra)) | np.isin(spectra.mol_id[acquisitions], list(excluded))).all():
        raise ValueError("an e180 dev acquisition is not training-excluded")
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
        keys = list(pool.map(metric_key, structures["smiles"].to_list(), chunksize=512))
    keyed = structures.with_columns(pl.Series("metric_key", keys, dtype=pl.String))
    equivalents = keyed.filter(pl.col("metric_key").is_in(sample["metric_key"].to_list()))
    leaking = equivalents.filter(~pl.col("mol_id").is_in(list(excluded)))
    if leaking.height:
        raise ValueError(f"{leaking.height} metric-equivalent corpus molecules of e180 dev truths are trained on")
    return {"e180_queries": sample.height, "metric_equivalents": equivalents.height, "trained_equivalents": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/fgate_20261109/dev")
    ap.add_argument("--config", type=Path, default=ROOT / "runs/forward/v2/config.json")
    ap.add_argument("--e180-per-cell", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--eval-pair-budget", type=int, default=400_000)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig()
    record = json.loads(args.config.read_text())
    record.pop("shape", None)
    apply_overrides(cfg, record)
    cfg.model.noise_gate = "peak"  # collate the spectrum features
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")

    sample = e180_sample(args.e180_per_cell, args.seed)
    checks = audit(sample, cfg, spectra, args.workers)
    fcp_queries = pl.read_parquet(FCP / "dev_queries.parquet")
    queries = pl.concat([fcp_queries, sample.select(fcp_queries.columns).cast(fcp_queries.schema)])
    if set(queries["cell"]) != set(CELLS) or queries["qid"].n_unique() != queries.height:
        raise ValueError("development cells or query ids are not as designed")
    report = pl.read_parquet(REPORT / "report_candidates.parquet", columns=COLUMNS)
    candidates = pl.concat([pl.read_parquet(FCP / "dev_candidates.parquet", columns=COLUMNS),
                            report.filter(pl.col("qid").is_in(sample["qid"].to_list()))])
    paths = {"dev_queries": out / "dev_queries.parquet", "dev_candidates": out / "dev_candidates.parquet",
             "e180_sample": out / "sample.parquet"}
    queries.write_parquet(paths["dev_queries"])
    candidates.write_parquet(paths["dev_candidates"])
    sample.select("qid", "cell").write_parquet(paths["e180_sample"])

    store, rows = candidate_store(candidates["smiles"].to_list(), args.workers)
    supported = store.status[rows] != 2
    indices = np.flatnonzero(supported)
    query_spectra = dict(queries.select("qid", "spectra").iter_rows())
    qids = candidates["qid"].to_list()
    items = [(int(rows[i]), list(query_spectra[qids[i]])) for i in indices]
    R = cfg.spectra_per_mol
    units = [(i, mol, specs[j:j + R]) for i, (mol, specs) in enumerate(items) for j in range(0, len(specs), R)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(mol, specs) for _, mol, specs in units], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, args.eval_pair_budget)
    dataset = PackedItems(store, make_collator(spectra, shape, cfg), units, costs)
    batchdir = out / "batches"
    batchdir.mkdir(exist_ok=True)
    records = []
    for i, batch in enumerate(DataLoader(dataset, batch_size=None, num_workers=args.workers)):
        buf, owner = batchdir / f"{i:06d}.npy", batchdir / f"{i:06d}_owner.npy"
        np.save(buf, batch["buf"].numpy())
        np.save(owner, batch["owner"].numpy())
        records.append({"buffer": portable(buf), "buffer_sha256": sha256(buf), "owner": portable(owner),
                        "owner_sha256": sha256(owner), "n_spectra": batch["n_spectra"]})
    paths["batches_index"] = out / "batches.json"
    paths["batches_index"].write_text(json.dumps({"shape": asdict(shape), "batches": records, "n_items": len(items),
                                                  "candidate_indices": indices.tolist()}, indent=2) + "\n")
    paths["metric_implementation"] = ROOT / "src/casmi/chem.py"
    manifest = {
        "version": 1, "status": "ready", "selection": "ranking_macro_mrr25", "cells": list(CELLS),
        "metric": "stereo-stripped tautomer InChIKey14; same-formula real W1 shortlist; deduplicate metric keys; "
                  "all-query MRR25; equal six-cell mean (np/pub/e180 x C2/C3)",
        "dev_ids": queries["qid"].to_list(), "e180_sample": {"per_cell": args.e180_per_cell, "seed": args.seed},
        "audit": checks, "inputs": {name: {"path": portable(path), "sha256": sha256(path)} for name, path in paths.items()},
        "collation_config": {name: getattr(cfg, name) for name in COLLATION_FIELDS},
        "evaluation_pair_budget": args.eval_pair_budget, "candidate_count": candidates.height,
        "supported_candidates": int(supported.sum()), "batch_count": len(records),
        "limitations": ["np/pub rows and ids are FCP's (previously inspected); e180 rows are W1's same-formula rows.",
                        "Selection on these e180 queries: read standalone e180 also without them."],
    }
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("candidate_count", "supported_candidates", "batch_count", "audit")}),
          flush=True)


if __name__ == "__main__":
    main()
