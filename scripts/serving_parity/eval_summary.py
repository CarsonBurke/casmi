"""CPU: summarize eval_stage2.py outputs: OOF rule vs serving rule per query, by pool and class.

Rules (r = readout input, b = booster):
  oof        held-out head + held-out booster (what stage 2 was trained/evaluated with)
  serve      5-head mean readout + 5-booster mean (what Kaggle serving computes)
  ro_mean    5-head mean readout + held-out booster (readout aggregation alone)
  b_mean     held-out head readout + 5-booster mean (booster aggregation alone)
  serve_b{f} 5-head mean readout + booster f alone (spread of single members under serving inputs)
For e180 queries no readout head or booster trained on the query, so every rule is out of sample there and the
difference is the aggregation effect alone; on np/pub (trained) queries 4/5 of each mean saw the query.
RR is the expected MRR@25 term within the shortlist (rows outside it rank below; truth outside it scores 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.query_rr import per_query

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="name=eval_stage2 parquet")
    ap.add_argument("--strata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    strata = pl.read_parquet(args.strata).select("qid", "pool", "cls")
    report = {}
    for spec in args.inputs:
        name, path = spec.split("=", 1)
        t = pl.read_parquet(path).sort("qid", "ik14")
        fold = t["fold"].to_numpy()
        qid = t["qid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
        truth = t["is_true"].to_numpy()
        tab = pl.DataFrame({"qid": qid[starts]}).join(strata, on="qid", how="left").with_columns(
            pl.col("pool").fill_null("other"), pl.col("cls").fill_null("?"))
        for suffix in ("", "_clr"):
            col = lambda r, f: t[f"{r}_b{f}{suffix}"].to_numpy()  # noqa: E731
            held = lambda r: np.choose(fold, [col(r, f) for f in range(5)])  # noqa: E731
            mean = lambda r: np.mean([col(r, f) for f in range(5)], 0)  # noqa: E731
            rules = {"oof": held("oof"), "serve": mean("mean5"), "ro_mean": held("mean5"), "b_mean": mean("oof")}
            rules |= {f"serve_b{f}": col("mean5", f) for f in range(5)}
            rr = {k: np.nan_to_num(per_query(starts, truth, v)) for k, v in rules.items()}
            group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(qid)]))
            top1 = {}  # per query, the row of its top-1 answer (ties broken by row order, i.e. ik14)
            for k, v in rules.items():
                top1[k] = (pl.DataFrame({"g": group, "v": v, "i": np.arange(len(v))})
                           .sort("g", "v", "i", descending=[False, True, False])
                           .group_by("g", maintain_order=True).first()["i"].to_numpy())
            q = tab.with_columns(**{k: pl.Series(v) for k, v in rr.items()},
                                 **{f"t1chg_{k}": pl.Series(top1[k] != top1["oof"]) for k in rules if k != "oof"})
            groups = [("all", q), ("e180 (untrained, clean)", q.filter(pl.col("pool") == "e180")),
                      ("np+pub (trained, 4/5 in-sample)", q.filter(pl.col("pool").is_in(["np", "pub"])))]
            groups += [(f"{p}/{c}", q.filter((pl.col("pool") == p) & (pl.col("cls") == c)))
                       for p, c in q.select("pool", "cls").unique().sort("pool", "cls").iter_rows()]
            out = {}
            for g, sub in groups:
                if not sub.height:
                    continue
                row = {"n": sub.height}
                for k in rules:
                    row[f"mrr_{k}"] = float(sub[k].mean())
                    if k != "oof":
                        d = (sub[k] - sub["oof"]).to_numpy()
                        row[f"d_{k}"] = float(d.mean())
                        row[f"se_{k}"] = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
                        row[f"top1chg_{k}"] = float(sub[f"t1chg_{k}"].mean())
                sb = [row[f"mrr_serve_b{f}"] for f in range(5)]
                row["serve_single_booster_spread"] = [min(sb), max(sb)]
                out[g] = row
            report[f"{name}{suffix or '_asis'}"] = out
            for g in ("all", "e180 (untrained, clean)", "np+pub (trained, 4/5 in-sample)"):
                r = out[g]
                print(f"{name}{suffix or '_asis'} {g:34s} n {r['n']:4d} oof {r['mrr_oof']:.4f} serve {r['mrr_serve']:.4f} "
                      f"(d {r['d_serve']:+.4f}±{r['se_serve']:.4f}, top1chg {r['top1chg_serve']:.3f}) "
                      f"ro_mean d {r['d_ro_mean']:+.4f}±{r['se_ro_mean']:.4f} b_mean d {r['d_b_mean']:+.4f}±{r['se_b_mean']:.4f} "
                      f"single-booster spread {r['serve_single_booster_spread'][0]:.4f}-{r['serve_single_booster_spread'][1]:.4f}",
                      flush=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
