"""GPU: per-head and 5-head-mean forward readout scores on an eval Stage-2 shortlist (run with W1TREE=1).

Uses the frozen W1 tree's `casmi.forward.readout` exactly as its `main` built the OOF table stage 2 trained on
(same shortlist, query folds, PeakTable and fp32 `predict`), with the saved fold readouts. Per row it writes
`head{i}` (head i alone, centered per query), `mean5` (the five heads' mean, centered: W1's test-time
`readout_scores`), `oof_re` (each query's held-out head: the OOF rule) and `fold`; and checks `oof_re` against
the stored OOF table stage 2 was trained on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.forward.readout import PeakTable, load_readouts, peak_rows, predict
from casmi.rank import KEYS, query_folds, stage2_shortlist

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--peaks", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--rerank", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.monotonic()
    device = torch.device("cuda")

    full, short = stage2_shortlist(args.pool, args.rerank, 500)
    cands = full.filter(pl.Series(short)).select(*KEYS, "is_true")
    uq = cands["qid"].unique().sort()
    fold = query_folds(len(uq), 5)
    cands = cands.join(pl.DataFrame({"qid": uq, "q": np.arange(len(uq)), "fold": fold}), on="qid")
    cands, scored = peak_rows(cands, pl.read_parquet(args.scores, columns=[*KEYS, "fwd_ll"]), args.peaks)
    table = PeakTable(args.peaks, scored, len(uq), device)
    models = load_readouts(args.model, device)
    t_load = time.monotonic() - t0
    allq = np.arange(len(uq))
    cols = {}
    for i, m in enumerate(models):
        out = torch.full((len(scored),), torch.nan, device=device)
        predict([m], table, allq, out)
        cols[f"head{i}"] = out.cpu().numpy()
    out = torch.full((len(scored),), torch.nan, device=device)
    predict(models, table, allq, out)
    cols["mean5"] = out.cpu().numpy()
    out = torch.full((len(scored),), torch.nan, device=device)
    for f in range(5):
        predict([models[f]], table, np.flatnonzero(fold == f), out)
    cols["oof_re"] = out.cpu().numpy()
    res = cands.select(*KEYS, "fold").join(scored.select(*KEYS, *[pl.Series(k, v) for k, v in cols.items()]),
                                           on=KEYS, how="left")
    stored = pl.read_parquet(args.oof)
    chk = res.join(stored, on=KEYS, how="left").select("oof_re", "fwd_readout").drop_nulls()
    d = (chk["oof_re"] - chk["fwd_readout"]).abs()
    report = {"rows": res.height, "queries": len(uq), "scored": scored.height, "checked": chk.height,
              "oof_re_vs_stored_maxabs": float(d.max()), "oof_re_vs_stored_exact": float((d == 0).mean()),
              "load_s": t_load, "total_s": time.monotonic() - t0}
    print(json.dumps(report), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
