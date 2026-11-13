"""Within-formula (isomer) versus between-formula slope of each evidence score's total PoE contribution
(sum of its z, fgap and pct reads), in nats per within-query SD of the raw score. An evidence whose reads
cancel within a formula but not between formulas is used to choose the formula, not the isomer."""
import json

import numpy as np
import polars as pl

from scripts.weight_space.poe_read import PoERanker
from scripts.weight_space.poe_read import ARTIFACTS, OUT, SHORT

t = pl.read_parquet(SHORT).sort("qid", "ik14")
res = {}
for tag, path in ARTIFACTS.items():
    r = PoERanker.load(path)
    C = np.load(OUT / f"contrib_{tag}.npy")
    out = {}
    for e in r.evidence:
        js = [i for i, n in enumerate(r.continuous) if n.split(".")[0] == e]
        d = t.select("qid", "formula", pl.col(e).cast(pl.Float64).alias("x")).with_columns(c=C[:, js].sum(1).astype(np.float64))
        d = d.with_columns(xs=(pl.col("x") - pl.col("x").mean().over("qid")) / pl.col("x").std().over("qid"))
        d = d.filter(pl.col("xs").is_finite())
        w = d.with_columns(xw=pl.col("xs") - pl.col("xs").mean().over("qid", "formula"),
                           cw=pl.col("c") - pl.col("c").mean().over("qid", "formula"))
        bw = (d.group_by("qid", "formula").agg(xb=pl.col("xs").mean(), cb=pl.col("c").mean(), n=pl.len())
              .with_columns(xb=pl.col("xb") - pl.col("xb").mean().over("qid"), cb=pl.col("cb") - pl.col("cb").mean().over("qid")))
        xw, cw = w["xw"].to_numpy(), w["cw"].to_numpy()
        xb, cb, nb = bw["xb"].to_numpy(), bw["cb"].to_numpy(), bw["n"].to_numpy().astype(float)
        out[e] = {"within_formula_slope": float((xw * cw).sum() / (xw * xw).sum()),
                  "between_formula_slope": float((nb * xb * cb).sum() / (nb * xb * xb).sum()),
                  "within_var_share_of_x": float((xw ** 2).sum() / (w["xs"].to_numpy() ** 2).sum())}
    res[tag] = out
    print(tag)
    for e, v in out.items():
        print(f"  {e:14s} within {v['within_formula_slope']:+.2f}  between {v['between_formula_slope']:+.2f}  "
              f"within-share of x var {v['within_var_share_of_x']:.2f}")
(OUT / "within_formula.json").write_text(json.dumps(res, indent=1))
