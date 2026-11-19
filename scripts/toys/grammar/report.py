"""Toy T-D, G1 read: reach@N, closure size and MRR after a prior, overall and by NPClassifier pathway, against the
structure database's same-formula bucket.

    python report.py CLOSURE_OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
res = Path(sys.argv[1])
t = pl.read_parquet(res / "targets.parquet")

db = res / "db_formula.parquet"
if not db.exists():
    want = t.select("formula").unique()
    (pl.scan_parquet(ROOT / "data/db/structures.parquet").select("formula", "in_coconut", "in_lotus")
     .join(want.lazy(), on="formula", how="semi")
     .group_by("formula").agg(db=pl.len(), db_np=(pl.col("in_coconut") | pl.col("in_lotus")).sum())
     .collect(engine="streaming").write_parquet(db))
t = t.join(pl.read_parquet(db), on="formula", how="left").with_columns(pl.col("db", "db_np").fill_null(0))
npc = pl.read_parquet(ROOT / "data/tmp/toys_20261119/npclass_ik14.parquet")
t = t.join(npc, on="ik14", how="left").with_columns(
    pw=pl.col("pw").fill_null("unlabelled").str.split(" $ ").list.first(),
    sc=pl.col("sc").fill_null("unlabelled").str.split(" $ ").list.first())


PRIORS = ("p0", "p1", "p2", "p3", "p4")


def summary(g: pl.DataFrame) -> dict:
    """reach, reach@N, MRR@25 (unreached = 0) and median rank given reached per prior, set sizes."""
    r = g["reached"].to_numpy()
    out = {"n": g.height, "reach": r.mean(), "pairs_med": g["pairs"].median(), "db_med": g["db"].median(),
           "db_np_med": g["db_np"].median()}
    for p in PRIORS:
        rk = np.nan_to_num(g[f"rank_{p}"].to_numpy(), nan=np.inf)
        for n_ in (25, 1000, 100_000):
            out[f"{p}@{n_ // 1000}k" if n_ >= 1000 else f"{p}@{n_}"] = np.mean(r & (rk <= n_))
        if p != "p0":
            out[f"mrr_{p}"] = np.where(r, np.nan_to_num(g[f"rr_{p}"].to_numpy()), 0.0).mean()
        out[f"rk_{p}|r"] = float(np.median(rk[r])) if r.any() else np.nan
    return out


pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(250)
rows = [{"cell": "all", **summary(t)}]
for col in ("pw", "sc"):
    for name, g in sorted(t.group_by(col), key=lambda x: -x[1].height):
        if g.height >= (40 if col == "sc" else 10):
            rows.append({"cell": f"{col}:{name[0]}", **summary(g)})
for lo, hi in (() if t["nn_tanimoto"].null_count() == t.height else ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01))):
    g = t.filter((pl.col("nn_tanimoto") >= lo) & (pl.col("nn_tanimoto") < hi))
    rows.append({"cell": f"nn {lo}-{hi}", **summary(g)})
for lo, hi in ((0, 21), (21, 31), (31, 41), (41, 999)):
    g = t.filter((pl.col("heavy") >= lo) & (pl.col("heavy") < hi))
    rows.append({"cell": f"heavy {lo}-{hi}", **summary(g)})
tab = pl.DataFrame(rows)
print(tab.with_columns(pl.selectors.float().round(3)))
tab.write_parquet(res / "summary.parquet")
q = t.select(pl.col("pairs", "listed", "db", "db_np").quantile(.1).name.suffix("_q10")).hstack(
    t.select(pl.col("pairs", "listed", "db", "db_np").quantile(.9).name.suffix("_q90")))
print(q)
print("pairs / db (median of ratio):", (t["pairs"] / t["db"].clip(1)).median(),
      " pairs / db_np:", (t["pairs"] / t["db_np"].clip(1)).median())
