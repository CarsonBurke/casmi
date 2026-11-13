"""GPU: recompute the A3 served neural evidence for the visible panel's Stage-2 rows at one precision.

Run with PYTHONPATH=<tree>/src, where <tree> is a copy of the A3 overlay's source with the overlay's models
(`data/tmp/serving_parity_20261109/tree`). `--precision fp16` emulates a T4 the way the kernel decides it:
`torch.cuda.is_bf16_supported` reports False, so `casmi.device.amp_dtype` (inverse, forward) and
`casmi.forward.readout.inference_precision` (readout) both pick fp16. `bf16` leaves the GPU's native choice.

Writes to --out: inverse.parquet (inv/xe/joint columns), fwd.parquet (fwd_ll, fwd_explained), forward_peaks/,
readout.parquet (served fwd_readout: 5-head mean, centered per query) and readout_heads.parquet (each head's
raw score and its own per-query-centered score `head{i}`, the single-member OOF form), timings.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp16", "bf16"], required=True)
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True, help="panel dir with stage2_rows.parquet")
    ap.add_argument("--phases", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.precision == "fp16":
        torch.cuda.is_bf16_supported = lambda *a, **k: False  # noqa: E731  (T4: no native bf16)
    want = torch.float16 if args.precision == "fp16" else torch.bfloat16

    from casmi.device import amp_dtype  # noqa: E402
    from casmi.forward import readout as ro  # noqa: E402
    from casmi.forward.predict import forward_scores_with_peaks  # noqa: E402
    from casmi.inverse.score import load_inverse, score_candidates  # noqa: E402
    from casmi.queries import read_queries  # noqa: E402
    from casmi.spectra import SpectrumStore  # noqa: E402

    assert Path(sys.modules["casmi"].__file__).resolve().is_relative_to(args.tree.resolve()), "wrong casmi tree"
    assert amp_dtype() == want and ro.inference_precision("cuda") == want, (amp_dtype(), ro.inference_precision("cuda"))
    print(f"precision {want}, device {torch.cuda.get_device_name()}", flush=True)

    models = args.tree / "data/models"
    args.out.mkdir(parents=True, exist_ok=True)
    timings = {"precision": str(want), "device": torch.cuda.get_device_name()}
    rows = pl.read_parquet(args.panel / "stage2_rows.parquet", columns=["qid", "ik14", "smiles", "formula"])
    assert rows["qid"].is_sorted()
    queries = read_queries(args.phases / "prepare/queries.parquet")
    queries = queries.filter(pl.col("qid").is_in(rows["qid"].unique().implode()))
    qstore = SpectrumStore(args.test / "spectra_store")
    device = torch.device("cuda")

    t = time.monotonic()
    model, cfg = load_inverse(models / "inverse.pt", device, "unknown")
    inv = score_candidates(model, cfg, rows.select("qid", "ik14", "smiles", "formula"), queries, qstore, device,
                           workers=args.workers)
    del model
    torch.cuda.empty_cache()
    inv.write_parquet(args.out / "inverse.parquet")
    timings["inverse_s"] = time.monotonic() - t
    print(f"inverse {timings['inverse_s']:.0f} s, columns {inv.columns}", flush=True)

    t = time.monotonic()
    peaks = args.out / "forward_peaks"
    fwd = forward_scores_with_peaks(models / "forward.pt", rows.select("qid", "ik14", "smiles"),
                                    dict(queries.select("qid", "spectra").iter_rows()), qstore, args.workers, peaks=peaks)
    fwd.write_parquet(args.out / "fwd.parquet")
    timings["forward_s"] = time.monotonic() - t
    print(f"forward {timings['forward_s']:.0f} s, columns {fwd.columns}", flush=True)

    t = time.monotonic()
    served = ro.readout_scores(models / "readout.pt", peaks, fwd)
    served.write_parquet(args.out / "readout.parquet")
    timings["readout_s"] = time.monotonic() - t


    @torch.inference_mode()
    def readout_heads(model_path: Path, peaks_path: Path, fwd_table: pl.DataFrame, max_peak_cells: int = 1_048_576):
        """`casmi.forward.readout.readout_scores` verbatim, but keeping each head's raw score (5, n)."""
        shape = ro.tile_shape(max_peak_cells)
        network = ro.load_readouts(model_path, device)
        compiled = torch.compile(network, fullgraph=True, dynamic=False)
        table = ro.PeakCache(peaks_path, fwd_table)
        raw_out = np.full((5, fwd_table.height), np.nan, np.float32)
        nc, npk = shape
        density = torch.empty(shape, device=device, dtype=torch.float16)
        best = torch.empty(npk, device=device, dtype=torch.float32)
        reach = torch.empty(npk, device=device, dtype=torch.float32)
        desc = torch.empty((npk, ro.N_DESCRIPTORS), device=device, dtype=torch.float32)
        weight = torch.empty(npk, device=device, dtype=torch.float32)
        coefficient = torch.stack([head.a.float() for head in network.heads])
        for qrows, descriptors, weights in table.query_rows():
            offsets = qrows["peak_off"].to_numpy().astype(np.int64)
            n_peaks = len(weights)
            qbest, qreach = table.context(offsets, n_peaks, shape)
            raw = np.empty((5, len(offsets)), np.float32)
            for c in range(0, len(offsets), nc):
                size = min(nc, len(offsets) - c)
                correction = torch.zeros((5, nc), device=device, dtype=torch.float32)
                for p in range(0, n_peaks, npk):
                    length = min(npk, n_peaks - p)
                    density.fill_(-torch.inf)
                    best.fill_(-torch.inf)
                    reach.zero_()
                    desc.zero_()
                    weight.zero_()
                    density[:size, :length].copy_(torch.from_numpy(table.density_tile(offsets[c:c + size], p, length)))
                    best[:length].copy_(torch.from_numpy(qbest[p:p + length]))
                    reach[:length].copy_(torch.from_numpy(qreach[p:p + length]))
                    desc[:length].copy_(torch.from_numpy(descriptors[p:p + length].copy()))
                    weight[:length].copy_(torch.from_numpy(weights[p:p + length].astype(np.float32)))
                    correction.add_(compiled(density, best, reach, desc, weight))
                ll = torch.as_tensor(qrows["fwd_ll"][c:c + size].to_numpy(), dtype=torch.float32, device=device)
                raw[:, c:c + size] = (correction[:, :size] + coefficient[:, None] * ll).cpu().numpy()
            raw_out[:, qrows["_row"].to_numpy()] = raw
        return raw_out


    t = time.monotonic()
    raw = readout_heads(models / "readout.pt", peaks, fwd)
    timings["readout_heads_s"] = time.monotonic() - t
    heads = fwd.select("qid", "ik14").with_columns(
        [pl.Series(f"raw{i}", raw[i], nan_to_null=True) for i in range(5)])
    heads = heads.with_columns(
        [(pl.col(f"raw{i}") - pl.col(f"raw{i}").max().over("qid")).alias(f"head{i}") for i in range(5)]
        + [(pl.mean_horizontal(*[pl.col(f"raw{i}") for i in range(5)])).alias("raw_mean")])
    heads = heads.with_columns((pl.col("raw_mean") - pl.col("raw_mean").max().over("qid")).alias("mean_centered"))
    heads.write_parquet(args.out / "readout_heads.parquet")
    chk = heads.select("mean_centered").hstack(served.select("fwd_readout")).drop_nulls()
    diff = (chk["mean_centered"] - chk["fwd_readout"]).abs().max()
    timings["heads_vs_served_maxabs"] = float(diff)
    print(f"readout {timings['readout_s']:.0f} s; heads {timings['readout_heads_s']:.0f} s; "
          f"5-head mean vs served max |d| {diff:.3g}", flush=True)
    timings["max_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    (args.out / "timings.json").write_text(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
