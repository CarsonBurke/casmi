"""Per-row cost of each scoring stage next to what the hardware can do, on fragcost's rows.

    python scripts/e2s/stage_bounds.py --out data/tmp/e2s_20261109/fragcost

CPU (one process): store slicing per row (the reads a loader needs), `item_table` and `match_peaks` per
(row, spectrum) separately, and the item table's bytes against this core's measured streaming write rate.
GPU: fwd-v2's forward FLOPs on real batches (`torch.utils.flop_counter`, eager) against measured bf16 matmul
throughput, and the batch buffer's bytes against measured device copy bandwidth. Writes `stage_bounds.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader_cost import rows_of  # noqa: E402

from casmi.device import amp_dtype  # noqa: E402
from casmi.forward.data import (  # noqa: E402
    I_H,
    I_O,
    MATCH_ABS,
    MATCH_PPM,
    N_LOSS,
    item_costs,
    item_table,
    match_peaks,
)
from casmi.forward.score import PackedItems, load_model  # noqa: E402
from casmi.forward.train import fit_batch_shape, make_collator  # noqa: E402
from casmi.molstore import MolStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402


def cpu(store, spectra, collator, items) -> dict:
    sp = spectra
    t_slice = 0.0
    for m, _ in items:
        t = time.perf_counter()
        store.fragments(m), store.formula_table(m), store.bond_arrays(m), store.atoms(m)
        t_slice += time.perf_counter() - t
    t_item = t_match = 0.0
    calls = cells = 0
    for m, specs in items:
        fv, fm = store.formula_table(m)
        fm = np.asarray(fm, np.float64)
        order = np.argsort(fm, kind="stable")
        h, o = fv[:, I_H].astype(np.int64), fv[:, I_O].astype(np.int64)
        for s in specs:
            a = int(sp.adduct_id[s])
            t = time.perf_counter()
            imz, ivalid = item_table(fm, h, o, int(sp.adducts.charge[a]), float(sp.adducts.carrier_mass[a]),
                                     int(collator.carrier_h[a]), N_LOSS - 1)
            t_item += time.perf_counter() - t
            mz, _ = collator.peaks(s)
            t = time.perf_counter()
            match_peaks(imz, ivalid, fm, order, mz, MATCH_PPM, MATCH_ABS)
            t_match += time.perf_counter() - t
            calls += 1
            cells += imz.size
    x = np.empty(64 * 2**20, np.float64)
    t = time.perf_counter()
    for _ in range(5):
        x.fill(1.0)
    write_gbs = 5 * x.nbytes / (time.perf_counter() - t) / 1e9
    n = len(items)
    item_bytes = cells * 9  # float64 m/z + bool validity
    return {"rows": n, "calls": calls, "slice_us_per_row": 1e6 * t_slice / n,
            "item_table_us_per_call": 1e6 * t_item / calls, "match_peaks_us_per_call": 1e6 * t_match / calls,
            "item_cells_per_call": cells / calls, "core_write_gb_s": write_gbs,
            "item_table_write_bound_us_per_call": 1e6 * item_bytes / calls / (write_gbs * 1e9)}


def gpu(model, store, spectra, cfg, units, costs, n_batches: int) -> dict:
    dev = torch.device("cuda")
    a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        a @ a
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    tflops = 20 * 2 * 8192**3 / (time.perf_counter() - t) / 1e12
    big = torch.empty(2**30, dtype=torch.uint8, device=dev)
    dst = torch.empty_like(big)
    dst.copy_(big)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        dst.copy_(big)
    torch.cuda.synchronize()
    copy_gbs = 10 * 2 * big.nbytes / (time.perf_counter() - t) / 1e9  # read + write
    del a, big, dst
    shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
    collator = make_collator(spectra, shape, cfg)
    ds = PackedItems(store, collator, units, costs)
    flops, pairs = [], []
    model.eval()
    for i, batch in enumerate(ds):
        if i == n_batches:
            break
        views = shape.views(batch["buf"].to(dev))
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype()), FlopCounterMode(display=False) as fc:
            model(views)
        flops.append(fc.get_total_flops())
        pairs.append(int(batch["n_spectra"]))
    return {"bf16_matmul_tflops": tflops, "d2d_gb_s": copy_gbs, "buffer_mb": shape.layout()[1] / 2**20,
            "forward_gflop_per_batch": float(np.mean(flops)) / 1e9, "spectra_per_batch": float(np.mean(pairs)),
            "batches": len(flops), "batches_total": len(ds.batches)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_table.parquet"))
    ap.add_argument("--queries", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_queries.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/forward/v2/best.pt"))
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows, by_q = rows_of(args.table, args.queries, 40, 256, 0)
    store = MolStore(args.out / "store")
    assert len(store) == rows.height, "not fragcost's store"
    spectra = SpectrumStore()
    model, cfg = load_model(args.ckpt, torch.device("cuda"))
    items = [(i, [int(s) for s in by_q[q]]) for i, q in enumerate(rows["qid"].to_list()) if store.status[i] != 2]
    R = cfg.spectra_per_mol
    units = [(i, m, sp[j:j + R]) for i, (m, sp) in enumerate(items) for j in range(0, len(sp), R)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(m, s) for _, m, s in units], cfg.max_peaks)
    collator = make_collator(spectra, fit_batch_shape(costs, cfg, cfg.pair_budget), cfg)
    item_table(np.zeros(1), np.zeros(1, np.int64), np.zeros(1, np.int64), 1, np.nan, 0, 2)  # load numba cache
    out = {"cpu": cpu(store, spectra, collator, items),
           "gpu": gpu(model, store, spectra, cfg, units, costs, args.batches),
           "spectra_per_row": sum(len(s) for _, s in items) / len(items)}
    (args.out / "stage_bounds.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
