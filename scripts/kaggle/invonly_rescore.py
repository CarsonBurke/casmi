"""The served inverse (W1's v3_frag) alone over every known candidate of bench v3 dev's pool, under the timstof and the
qtof token: the dev read behind the inverse-only token pair (lead b7278aa6, ABLATIONS 2026-11-22 "the e-m1:mk@300
release on the lean path, and its token probe").

The kernel's `casmi.submit --mode inverse` ranks each query's database and library candidates (`build_candidates`: no
generation, no ranker) by `inv_mean`, with every test spectrum read under one token. On dev those candidates are the
pool's known rows (PubChem, COCONUT, LOTUS or the library: `casmi.rank.KNOWN`), 22.0M of 41.5M. Each is scored once per
token, sharing the molecule tower (`score_joint(domains=...)`), in blocks of whole queries so that a block's tables, not
the pool's, are resident. "timstof" is every np and e180 query's own token, so on those its scores must reproduce the
stored stage-1 `inv_mean` (data/eval_v2g/scores/inv_v3_frag.parquet) to float noise; that parity is written beside.

usage: invonly_rescore.py OUT_DIR [--workers 4] [--block-queries 200]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
CKPT = DATA.parent / "runs/inverse/v3_frag/best.pt"
POOL = DATA / "eval_v2g/pool.parquet"
STORED = DATA / "eval_v2g/scores/inv_v3_frag.parquet"
POOLS = DATA / "tmp/ranker_20261121/queries.parquet"  # the lab's query table: qid, pool, cls, family
DOMAINS = ("timstof", "qtof")
KNOWN = ("in_pubchem", "in_coconut", "in_lotus", "in_library")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--block-queries", type=int, default=200)
    args = ap.parse_args()

    import numpy as np
    import polars as pl
    import torch

    import casmi
    from casmi import usage
    from casmi.inverse.score import load_inverse, score_joint
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    assert Path(casmi.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2] / "src"), casmi.__file__
    blocks = args.out / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        t0 = time.time()
        known = pl.any_horizontal(pl.col(k).fill_null(False) for k in KNOWN)
        rows = (pl.scan_parquet(POOL).with_row_index("row").filter(known)
                .select("row", "qid", "ik14", "smiles", "formula", "is_true").collect())
        qids = rows["qid"].unique(maintain_order=True).to_list()
        queries = read_queries(DATA / "splits/queries.parquet").filter(
            pl.col("qid").is_in(pl.Series(qids).implode())).select("qid", "spectra")
        device = torch.device("cuda")
        model, cfg = load_inverse(CKPT, device, "unknown")
        store = SpectrumStore()
        for b, start in enumerate(range(0, len(qids), args.block_queries)):
            path = blocks / f"{b:04d}.parquet"
            if path.exists():  # a resumed run keeps its finished blocks
                continue
            part = pl.Series(qids[start:start + args.block_queries]).implode()
            cands = rows.filter(pl.col("qid").is_in(part))
            scores = score_joint(model, cfg, cands.select("qid", "ik14", "smiles", "formula"),
                                 queries.filter(pl.col("qid").is_in(part)), store, device, args.workers, domains=DOMAINS)
            assert scores.select("qid", "ik14").equals(cands.select("qid", "ik14"))
            cands.select("row", "qid", "ik14", "is_true").with_columns(
                scores.select(*(f"inv_mean_{d}" for d in DOMAINS))).write_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
            print(f"block {b}: {cands.height} rows, {time.time() - t0:.0f} s", flush=True)
        scores = pl.concat(pl.read_parquet(p) for p in sorted(blocks.glob("*.parquet"))).sort("row")
        assert scores.height == rows.height and scores["row"].equals(rows["row"])
        scores.write_parquet(args.out / "scores.parquet")

        # Parity: the stored stage-1 scores are the pool's rows in order, under each spectrum's own token.
        stored = pl.read_parquet(STORED, columns=["qid", "ik14", "inv_mean"])[scores["row"].to_numpy()]
        assert stored.select("qid", "ik14").equals(scores.select("qid", "ik14")), "the stored scores are not the pool's rows"
        pools = pl.read_parquet(POOLS, columns=["qid", "pool"]).with_columns(pl.col("qid").cast(pl.UInt32))
        both = scores.with_columns(ref=stored["inv_mean"]).join(pools, on="qid", how="left", maintain_order="left")
        parity = {pool: {"max_abs": float((g["inv_mean_timstof"] - g["ref"]).abs().max()),
                         "median_abs": float((g["inv_mean_timstof"] - g["ref"]).abs().median()),
                         "rows": g.height}
                  for (pool,), g in both.group_by("pool")}
        report = {"rows": scores.height, "queries": len(qids), "domains": DOMAINS, "parity_timstof_vs_stored": parity,
                  "wall_s": time.time() - t0, "ckpt": str(CKPT), "casmi": casmi.__file__}
    report["usage"] = scope.report()
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("rows", "parity_timstof_vs_stored", "wall_s")}, default=str))
    assert np.isfinite(scores.select(*(f"inv_mean_{d}" for d in DOMAINS)).to_numpy()).all()


if __name__ == "__main__":
    main()
