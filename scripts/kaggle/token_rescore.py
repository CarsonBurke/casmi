"""The served inverse (W1's v3_frag) over S2o-nbL's stage-2 shortlist on bench v3 dev, with the spectra conditioned as
each of several acquisition domains: the release-train component file for the domain-token read (lead's inverse/kaggle
item, 2026-11-21).

The kernel conditions every test spectrum as its own instrument_type's domain, so Enveda's timsTOF spectra get the
timstof token, whose only training spectra are Enveda-180's. This scores the same rows under "own" (what was served and
what stage 2 was fit on), qtof, orbitrap, timstof (a pub query forced to timstof is how the board serves pub-like
chemistry: Enveda timsTOF spectra) and unknown (an untrained row, inverse2 22270: the "not timstof" placebo). Molecule work is shared across domains (`score_joint(domains=...)`).

"own" must reproduce the shortlist's stored inv_mean/inv_max (data/tmp/anatomy_20261120/s2/cands.parquet, from
data/eval_v2g/scores/inv_v3_frag.parquet); the parity is written beside the scores and checked before anything is read.

usage: token_rescore.py OUT_DIR [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
CKPT = DATA.parent / "runs/inverse/v3_frag/best.pt"
ROSTER = DATA / "tmp/inverse2_20261121/shortlist/roster.parquet"  # (qid, ik14, smiles, formula), S2o-nbL's row order
STAGE2 = DATA / "tmp/anatomy_20261120/s2/cands.parquet"
DOMAINS = ("", "qtof", "orbitrap", "timstof", "unknown")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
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
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        t0 = time.time()
        roster = pl.read_parquet(ROSTER)
        stored = pl.read_parquet(STAGE2, columns=["qid", "ik14", "inv_mean", "inv_max"])
        assert roster.select("qid", "ik14").equals(stored.select(pl.col("qid").cast(pl.UInt32), "ik14"))
        queries = read_queries(DATA / "splits/queries.parquet").filter(
            pl.col("qid").is_in(roster["qid"].unique().implode())).select("qid", "spectra")
        device = torch.device("cuda")
        model, cfg = load_inverse(CKPT, device, "unknown")
        scores = score_joint(model, cfg, roster, queries, SpectrumStore(), device, args.workers, domains=DOMAINS)
        assert scores.select("qid", "ik14").equals(roster.select("qid", "ik14"))
        scores.write_parquet(args.out / "scores.parquet")

        pools = pl.read_parquet(DATA / "tmp/ranker_20261121/queries.parquet", columns=["qid", "pool"])
        own = scores.select("qid", "inv_mean_own", "inv_max_own").with_columns(
            stored["inv_mean"].alias("ref_mean"), stored["inv_max"].alias("ref_max")).join(
            pools.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid", how="left", maintain_order="left")
        parity = {
            pool: {agg: float((g[f"inv_{agg}_own"] - g[f"ref_{agg}"]).abs().max()) for agg in ("mean", "max")}
            for (pool,), g in own.group_by("pool")}
        spread = {c: float(scores[c].std()) for c in scores.columns[2:]}
        report = {"rows": scores.height, "queries": queries.height, "domains": DOMAINS, "parity_max_abs": parity,
                  "column_std": spread, "wall_s": time.time() - t0,
                  "ckpt": str(CKPT), "roster": str(ROSTER), "casmi": casmi.__file__}
    report["usage"] = scope.report()
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("rows", "parity_max_abs", "wall_s")}, default=str))
    assert np.isfinite(scores.select(pl.exclude("qid", "ik14")).to_numpy()).all()


if __name__ == "__main__":
    main()
