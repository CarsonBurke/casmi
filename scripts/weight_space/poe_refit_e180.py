"""Per-cell OOF MRR@25 (as-is lists, metric-key truth rows) for the served full PoE and the LB-weighted refit,
including the zero-weight e180 cells that neither objective sees; paired query bootstrap per cell."""
import copy
import json
import sys

import numpy as np
import polars as pl

from scripts.weight_space.poe_read import PoERanker
from scripts.weight_space.poe_read import ARTIFACTS, FOLDS, OUT, QUERIES, SHORT, contributions

tag, art = sys.argv[1], sys.argv[2]
man = json.loads(ARTIFACTS[art].read_text())
alt = copy.deepcopy(man)
for k in range(5):
    alt["folds"][k]["theta"] = np.load(OUT / "refit" / f"{tag}_theta_0.03_f{k}.npy").tolist()
t = pl.read_parquet(SHORT).sort("qid", "ik14")
q = pl.read_parquet(QUERIES).select("qid", "pool", "cls").join(pl.read_parquet(FOLDS), on="qid")
meta = t.select("qid", "is_true").join(q, on="qid", how="left", maintain_order="left")
fold = meta["fold"].to_numpy()
rr = {}
for name, m in ((art, man), (tag, alt)):
    _, s, _ = contributions(PoERanker(m), t, fold)
    d = meta.with_columns(s=s)
    best = d.filter("is_true").group_by("qid").agg(bt=pl.col("s").max())
    r = (d.join(best, on="qid", how="left").group_by("qid", "pool", "cls")
         .agg(above=((pl.col("s") > pl.col("bt")) & ~pl.col("is_true")).sum(), found=pl.col("bt").is_not_null().first())
         .with_columns(rr=pl.when(pl.col("found") & (pl.col("above") < 25)).then(1.0 / (pl.col("above") + 1)).otherwise(0.0))
         .sort("qid"))
    rr[name] = r
a, b = rr[art], rr[tag]
rng = np.random.default_rng(0)
res = {}
for (pool, cls), g in a.group_by("pool", "cls"):
    ids = g["qid"].to_numpy()
    x = a.filter(pl.col("qid").is_in(ids))["rr"].to_numpy()
    y = b.filter(pl.col("qid").is_in(ids))["rr"].to_numpy()
    boot = np.array([(y - x)[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)])
    res[f"{pool}/{cls}"] = {"n": len(x), art: float(x.mean()), tag: float(y.mean()), "delta": float((y - x).mean()),
                            "ci90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]}
for k in sorted(res):
    v = res[k]
    print(f"{k:8s} n {v['n']:4d} {art} {v[art]:.4f} {tag} {v[tag]:.4f} delta {v['delta']:+.4f} [{v['ci90'][0]:+.4f}, {v['ci90'][1]:+.4f}]")
(OUT / f"refit_cells_{tag}.json").write_text(json.dumps(res, indent=1))
