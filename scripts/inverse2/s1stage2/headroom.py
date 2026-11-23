"""Why S1-P's standalone gain (components.py: np +.083 RR@25 over v3_frag) does not reach stage 2: per lab query,
the standalone delta (S1-P - v3_frag, inv_mean RR@25) against stage 2's own RR under the reference arm (e-m1:mk, +2q)
and the stage-2 delta (e-m1:mk-s1p - e-m1:mk, +2q), at 300 and 1500 rounds. Per pool x class:
- headroom: where S1-P wins standalone, how much RR stage 2 already has there (1 - ref RR is all a column can add);
- transfer: the slope and correlation of the stage-2 delta on the standalone delta.
And the lead's cut 2: the stage-2 delta on queries whose truth is obscure (popularity bins 0-1, report.POPULARITY_EDGES:
prior_score < 4.5), per pool x class, with a family bootstrap (90%).
usage: headroom.py OUT_JSON   (run from the inverse2 worktree, as lab.py)"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path("scripts/ranker").resolve()))
import lab  # noqa: E402

S = Path("/home/marvin/Documents/repositories/casmi/data/tmp/inverse2_20261121/s1stage2")

if __name__ == "__main__":
    arms = ["e-m1:mk@300", "e-m1:mk-s1p@300", "e-m1:mk@1500", "e-m1:mk-s1p@1500"]
    per = lab.per_query(arms)
    sa = pl.read_parquet(S / "standalone_per_query.parquet", columns=["query_id", "v3_frag@25", "s1-p@25"])
    key = "query_id" if "query_id" in per.columns else None
    assert key, per.columns
    j = per.join(sa, on=key, how="inner", validate="1:1")
    assert j.height == per.height, (j.height, per.height)
    j = j.with_columns(sd=pl.col("s1-p@25") - pl.col("v3_frag@25"))
    out = {}
    for (cell,), g in j.group_by("cell", maintain_order=True):
        r = {"n": g.height, "standalone_delta": round(float(g["sd"].mean()), 4)}
        for k in ("300", "1500"):
            ref, arm = g[f"e-m1:mk@{k}+2q"].to_numpy(), g[f"e-m1:mk-s1p@{k}+2q"].to_numpy()
            d, sd = arm - ref, g["sd"].to_numpy()
            win = sd > 0
            r[k] = {"ref_rr": round(float(ref.mean()), 4), "s2_delta": round(float(d.mean()), 4),
                    "wins": int(win.sum()), "ref_rr_on_wins": round(float(ref[win].mean()), 4) if win.any() else None,
                    "s2_delta_on_wins": round(float(d[win].mean()), 4) if win.any() else None,
                    "losses": int((sd < 0).sum()),
                    "s2_delta_on_losses": round(float(d[sd < 0].mean()), 4) if (sd < 0).any() else None,
                    "corr": round(float(np.corrcoef(sd, d)[0, 1]), 3) if sd.std() > 0 and d.std() > 0 else None,
                    "slope": round(float(np.polyfit(sd, d, 1)[0]), 3) if sd.std() > 0 else None}
        out[cell] = r
    # cut 2: obscure truths (per-query rows are in the lab's query order: read_base keeps queries.parquet's)
    qid = pl.read_parquet(lab.LAB / "queries.parquet", columns=["qid"])["qid"]
    assert len(qid) == per.height
    pop = pl.read_parquet(lab.R.S2 / "popularity.parquet")
    p = per.with_columns(qid=qid).join(pop, on="qid", how="left", maintain_order="left")
    rng = np.random.default_rng(0)
    cut = {}
    for k in ("300", "1500"):
        d = p.with_columns(d=pl.col(f"e-m1:mk-s1p@{k}+2q") - pl.col(f"e-m1:mk@{k}+2q"))
        for name, sel in (("pop01", pl.col("truth_pop") < 4.5), ("pop0", pl.col("truth_pop") < 1.5),
                          ("pop23", pl.col("truth_pop") >= 4.5)):
            for (cell,), g in d.filter(sel).group_by("cell", maintain_order=True):
                fam = g["family"].to_numpy()
                u, inv = np.unique(fam, return_inverse=True)
                s_, n_ = np.bincount(inv, g["d"].to_numpy()), np.bincount(inv)
                pick = rng.integers(len(u), size=(2000, len(u)))
                ci = np.quantile(s_[pick].sum(1) / n_[pick].sum(1), [.05, .95])
                cut[f"{k}:{name}:{cell}"] = {"n": g.height, "ref": round(float(g[f"e-m1:mk@{k}+2q"].mean()), 4),
                                             "delta": round(float(g["d"].mean()), 4),
                                             "ci90": [round(float(v), 4) for v in ci]}
        # the share of each cell's truths in each popularity bin (whether the cut has any np queries)
    out["cut2"] = cut
    out["pop_bins"] = (p.filter(pl.col("truth_pop").is_not_null()).with_columns(
        b=pl.when(pl.col("truth_pop") < 1.5).then(0).when(pl.col("truth_pop") < 4.5).then(1)
        .when(pl.col("truth_pop") < 8.0).then(2).otherwise(3)).group_by("cell", "b").len().sort("cell", "b")
        .rows())
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
