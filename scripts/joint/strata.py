"""Strata of a realistic joint read (`realistic.py` per_query.parquet), for reporting only (labels define strata).

- truth multiplicity (the lead's np split): more than one true row (distinct InChIKey-14 drawings) vs one;
- prior: whether a rival out-ranks the truth on the catalogue prior in the scope's candidate set ("prior beaten",
  where the annotation prior fails and the board's obscure truths live) or not ("prior top").
Paired family-bootstrap 95% intervals, as in realistic.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from oracle import table
from realistic import catalogue_prior, family_ci


def labels() -> pl.DataFrame:
    t = catalogue_prior(table())
    out = []
    for scope in ("all", "known"):
        f = t if scope == "all" else t.filter(pl.col("cat") | pl.col("is_true"))
        truth = f.filter("is_true").group_by("qid").agg(truth_prior=pl.col("prior").max(), drawings=pl.col("ik14").n_unique())
        beaten = (f.join(truth, on="qid").group_by("qid")
                  .agg(beaten=((pl.col("prior") > pl.col("truth_prior")) & ~pl.col("is_true")).any()))
        out.append(truth.join(beaten, on="qid").with_columns(scope=pl.lit(scope)))
    return pl.concat(out).select("qid", "scope", multi=pl.col("drawings") > 1, prior_beaten="beaten")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", type=Path, required=True, help="realistic.py --out directory")
    args = ap.parse_args()
    pq = pl.read_parquet(args.read / "per_query.parquet").drop("multi").join(labels(), on=["qid", "scope"])
    report = {}
    for (scope, arm, over), g in pq.group_by("scope", "arm", "over", maintain_order=True):
        g = g.sort("qid")
        fam_idx = np.unique(g["family"].to_numpy(), return_inverse=True)[1]
        delta = (g["joint"] - g["base"]).to_numpy()
        rows = {}
        for name, mask in (("single truth", ~g["multi"]), ("multi truth", g["multi"]),
                           ("prior top", ~g["prior_beaten"]), ("prior beaten", g["prior_beaten"])):
            m = mask.to_numpy()
            rows[name] = {"n": int(m.sum()), "base": float(g["base"].to_numpy()[m].mean()),
                          "joint": float(g["joint"].to_numpy()[m].mean()), "delta": float(delta[m].mean()),
                          "delta_ci95": family_ci(delta, fam_idx, m)}
        report[f"{scope} | {arm} | over {over}"] = rows
    (args.read / "strata.json").write_text(json.dumps(report, indent=1))
    for k, rows in report.items():
        print(k)
        for name, x in rows.items():
            print(f"  {name:14s} n={x['n']:3d} base {x['base']:.3f} joint {x['joint']:.3f} "
                  f"d {x['delta']:+.3f} [{x['delta_ci95'][0]:+.3f}, {x['delta_ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
