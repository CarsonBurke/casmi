"""Where the PoE's training loss lives: share of the wh-weighted list NLL (OOF scores of the served full PoE,
as-is lists) carried by queries whose truth ranks beyond 25 (zero MRR@25 either way), by class."""
import json

import numpy as np
import polars as pl
from scipy.special import logsumexp

from scripts.weight_space.poe_read import OUT, QUERIES, SHORT

t = pl.read_parquet(SHORT, columns=["qid", "is_true"]).sort("qid")
s = np.load(OUT / "contrib_full.npy").sum(1, dtype=np.float64)
qid, true = t["qid"].to_numpy(), t["is_true"].to_numpy()
starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
ends = np.r_[starts[1:], len(qid)]
q = pl.read_parquet(QUERIES).select("qid", "cls", pl.col("wh").fill_null(0.0))
meta = dict(zip(q["qid"].to_list(), zip(q["cls"].to_list(), q["wh"].to_list(), strict=True), strict=True))
rows = []
for a, b in zip(starts, ends, strict=True):
    si, ti = s[a:b], true[a:b]
    cls, wh = meta[int(qid[a])]
    if not ti.any() or wh == 0:
        continue
    nll = logsumexp(si) - logsumexp(si[ti])
    above = int((si[~ti] > si[ti].max()).sum())
    rows.append((cls, wh, nll, above))
d = pl.DataFrame(rows, schema=["cls", "wh", "nll", "above"], orient="row").with_columns(w_nll=pl.col("wh") * pl.col("nll"))
tot = d["w_nll"].sum()
res = {"beyond25_nll_share": d.filter(pl.col("above") >= 25)["w_nll"].sum() / tot,
       "beyond25_wh_share": d.filter(pl.col("above") >= 25)["wh"].sum() / d["wh"].sum(),
       "rank1_nll_share": d.filter(pl.col("above") == 0)["w_nll"].sum() / tot,
       "by_class": d.group_by("cls").agg(nll_share=pl.col("w_nll").sum() / tot, wh_share=pl.col("wh").sum() / d["wh"].sum(),
                                         mean_nll=pl.col("nll").mean()).sort("cls").to_dicts()}
print(json.dumps(res, indent=1))
(OUT / "loss_budget.json").write_text(json.dumps(res, indent=1))
