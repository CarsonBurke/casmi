"""What a fragment-grounded likelihood costs at slice scale: per-candidate fragment enumeration and fwd-like
heads (fwd-v2's own architecture and weights, `casmi.forward`) on slices of up to 256 rows a query.

    python scripts/e2s/fragcost.py --table data/tmp/e2s_20261109/s0/gap/val_table.parquet \
        --queries data/tmp/e2s_20261109/s0/gap/val_queries.parquet --n 40 --out data/tmp/e2s_20261109/fragcost

Measures, on `n` queries' first `cands` rows (the truth among them):
  enumerate   `casmi.molstore.process_smiles` (k <= 3 cuts, the forward model's records) one process, ms a row,
              and a private store of all rows with `workers` processes (wall); fragments and formulas a row.
  score       `casmi.forward.score.score_items`' pass, split: loader alone (collation, CPU), then the GPU pass
              warm (second run; CUDA graphs captured), as rows/s and (row, spectrum) pairs/s, GPU time by
              events. A row is scored against all its query's spectra.
Nothing is written to the shared molecule cache.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
from casmi.device import amp_dtype
from casmi.forward.data import item_costs
from casmi.forward.score import PackedItems, load_model
from casmi.forward.train import fit_batch_shape, make_collator
from casmi.molstore import MolStore, build_store, process_smiles
from casmi.spectra import SpectrumStore


def gpu_pass(model, store, spectra, items, train_cfg, workers: int, repeats: int) -> list[dict]:
    """`score_items`' scatter path, timed: per repeat, wall, GPU milliseconds (events around each replay) and
    the loader's wait. The first repeat captures the graphs."""
    device = next(model.parameters()).device
    n_peaks = np.diff(spectra.peak_off)
    R = train_cfg.spectra_per_mol
    units = [(i, m, specs[j:j + R]) for i, (m, specs) in enumerate(items) for j in range(0, len(specs), R)]
    costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
    shape = fit_batch_shape(costs, train_cfg, train_cfg.pair_budget)
    collator = make_collator(spectra, shape, train_cfg)
    forward = GraphedForward(model, compile_static(model, train_cfg.compile_mode), StaticBatch(shape, device), amp_dtype())
    out = []
    for r in range(repeats):
        ds = PackedItems(store, collator, units, costs)
        loader = DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4)
        gpu, wait, batches = 0.0, 0.0, 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        it = iter(loader)
        while True:
            w = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            wait += time.perf_counter() - w
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            forward(batch["buf"])
            b.record()
            b.synchronize()
            gpu += a.elapsed_time(b) / 1000
            batches += 1
        out.append({"repeat": r, "wall_s": time.perf_counter() - t0, "gpu_s": gpu, "loader_wait_s": wait,
                    "batches": batches})
    loader_only = DataLoader(PackedItems(store, collator, units, costs), batch_size=None, num_workers=workers,
                             prefetch_factor=4)
    t0 = time.perf_counter()
    for _ in loader_only:
        pass
    out.append({"loader_only_s": time.perf_counter() - t0, "units": len(units),
                "pairs": int(sum(len(s) for _, _, s in units)), "shape": {k: int(v) for k, v in vars(shape).items()
                                                                       if isinstance(v, (int, np.integer))}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/forward/v2/best.pt"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--cands", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    queries = pl.read_parquet(args.queries).select(pl.col("qid").cast(pl.UInt32), "spectra")
    table = pl.read_parquet(args.table, columns=["qid", "smiles", "is_true"])
    qids = np.random.default_rng(args.seed).choice(table["qid"].unique().sort().to_numpy(), args.n, replace=False)
    rows = (table.filter(pl.col("qid").is_in(qids.tolist())).with_row_index("at")
            .sort(["qid", "is_true", "at"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(args.cands))
    smiles = rows["smiles"].to_list()
    result = {"queries": args.n, "rows": len(smiles), "rows_per_query": len(smiles) / args.n}

    sample = smiles[:: max(1, len(smiles) // 1000)]
    t0 = time.perf_counter()
    recs = [process_smiles(s) for s in sample]
    result["enumerate_ms_per_row_1proc"] = 1000 * (time.perf_counter() - t0) / len(sample)
    result["fragments_per_row"] = np.percentile([len(r.frag_lo) for r in recs], [50, 90, 99]).tolist()
    result["formulas_per_row"] = np.percentile([len(r.formulas) for r in recs], [50, 90, 99]).tolist()
    result["status"] = np.bincount([int(r.status) for r in recs], minlength=3).tolist()

    store_dir = args.out / "store"
    t0 = time.perf_counter()
    build_store(smiles, store_dir, workers=args.workers)
    result["store_wall_s"] = time.perf_counter() - t0
    result["store_rows_per_s"] = len(smiles) / result["store_wall_s"]
    store = MolStore(store_dir)

    spectra = SpectrumStore()
    by_q = dict(zip(queries["qid"].to_list(), queries["spectra"].to_list(), strict=True))
    ok = store.status != 2
    items = [(i, [int(s) for s in by_q[q]]) for i, q in enumerate(rows["qid"].to_list()) if ok[i]]
    result["scored_rows"] = len(items)
    result["spectra_per_query"] = float(np.mean([len(by_q[int(q)]) for q in qids]))

    model, train_cfg = load_model(args.ckpt, torch.device("cuda"))
    model.eval()
    result["fwd_params"] = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        passes = gpu_pass(model, store, spectra, items, train_cfg, args.workers, args.repeats)
    result["passes"] = passes
    warm = passes[args.repeats - 1]
    pairs = passes[-1]["pairs"]
    result["warm_rows_per_s_wall"] = len(items) / warm["wall_s"]
    result["warm_rows_per_s_gpu"] = len(items) / warm["gpu_s"]
    result["warm_pairs_per_s_gpu"] = pairs / warm["gpu_s"]
    result["loader_rows_per_s"] = len(items) / passes[-1]["loader_only_s"]
    result["gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
    (args.out / "fragcost.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
