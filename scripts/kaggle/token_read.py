"""The domain-token read (ABLATIONS 2026-11-22, "which domain token the served inverse should read hidden spectra
under"): each domain's `inv_mean` from `token_rescore.py` alone ranking each query's shortlist, best-of-spellings RR@25 and
full RR (the ranker lab's `per_query` convention: `casmi.bench` grouped RR over the bench rows), paired against "own" by pool
and by stratum (pool x truth NP membership), with family-cluster bootstrap 90% intervals.

usage: token_read.py TOKEN_DIR   (writes TOKEN_DIR/read.json and per_query.parquet)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ranker"))
import lab  # noqa: E402  (omni-full's readout as R, the shared bench and query table)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.bench.__main__ import query_rr  # noqa: E402

DOMAINS = ("own", "qtof", "orbitrap", "timstof", "unknown")


def boot(delta: np.ndarray, fam: np.ndarray, draws: int = 2000, seed: int = 0) -> list[float]:
    """90% interval of the mean paired delta, resampling families (congener series move together)."""
    ids, inv = np.unique(fam, return_inverse=True)
    sums, counts = np.bincount(inv, weights=delta), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(draws, len(ids)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return [float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("token", type=Path)
    args = ap.parse_args()
    scores = pl.read_parquet(args.token / "scores.parquet", columns=["qid", "ik14", *(f"inv_mean_{d}" for d in DOMAINS)])
    rows = pl.read_parquet(lab.R.assemble(lab.NET), columns=["qid", "ik14"])
    if not rows.select(pl.col("qid").cast(pl.UInt32), "ik14").equals(scores.select("qid", "ik14")):
        raise SystemExit("the rescore's rows are not the lab shortlist's, in order")
    b, listed, idx, _, _, q = lab.read_base("all")
    bench = {d: lab.R.to_bench(b, scores[f"inv_mean_{d}"].to_numpy().astype(np.float64), listed, idx)
             for d in DOMAINS}
    per = pl.concat([query_rr(b, bench, "all"), q], how="horizontal")
    # RR@25, as the board reads a 25-answer list: a truth below rank 25 is a miss (expected RR under ties, cut at 1/25)
    per = per.with_columns(pl.when(pl.col(d) >= 1 / 25).then(pl.col(d)).otherwise(0.0).alias(f"{d}@25") for d in DOMAINS)
    per.write_parquet(args.token / "per_query.parquet")
    report = {"queries": per.height}
    for metric in ("@25", ""):
        rr, delta = report.setdefault(f"rr{metric}", {}), report.setdefault(f"delta_vs_own{metric}", {})
        for key in ("pool", "unit"):
            for (g,), part in per.group_by(key, maintain_order=True):
                rr[g] = {d: float(part[f"{d}{metric}"].mean()) for d in DOMAINS} | {"n": part.height}
                fam = part["family"].to_numpy()
                diffs = {d: (part[f"{d}{metric}"] - part[f"own{metric}"]).to_numpy() for d in DOMAINS[1:]}
                delta[g] = {d: {"mean": float(x.mean()), "ci90": boot(x, fam)} for d, x in diffs.items()}
    (args.token / "read.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
