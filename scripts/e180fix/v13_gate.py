"""Could a v13 de novo pass gated on low Stage-1 confidence recover absent e180 C3 truths within the serving budget?

1. Reach: on the v13 pool panel (data/tmp/v13pool_20261108; production-formula v13@1000 rows added to the guided pool),
   the e180 truths absent from the guided pool that v13 puts in it, and their Stage-2 RR there.
2. Gate: does W1's guided Stage-1 confidence (data/eval_v2g/ranked_v3_frag_hn_nosid.parquet: top score, top-1 minus
   top-2 margin by metric-free ik14 rows) flag truth-absent queries? Per gate fraction (lowest confidence first),
   the share of e180 queries' absent truths inside the gate, on the e180 pool (the test's instrument) and on all
   queries; AUC of each signal for "truth absent".
3. Cost: measured v13 seconds per query (formulas.parquet `v13_seconds`, local GPU, BF16 compiled, 4096 draws + beam).
"""
from pathlib import Path

import numpy as np
import polars as pl

M = Path(__file__).resolve().parents[2]
V = M / "data/tmp/v13pool_20261108"
pl.Config.set_tbl_rows(40).set_tbl_width_chars(200).set_float_precision(3)

s = pl.read_parquet(V / "stage2_per_query.parquet")
ctrl = s.filter(pl.col("arm") == "control").select("qid", "pool", pl.col("present").alias("p0"), pl.col("rr").alias("rr0"))
trt = s.filter(pl.col("arm") == "guided").select("qid", pl.col("present").alias("p1"), pl.col("rr").alias("rr1"))
panel = ctrl.join(trt, on="qid")
print("1. reach on the v13 panel (absent = truth not a guided-pool candidate):")
print(panel.group_by("pool").agg(pl.len().alias("queries"), (~pl.col("p0")).sum().alias("absent"),
                                 (~pl.col("p0") & pl.col("p1")).sum().alias("reached by v13"),
                                 pl.col("rr1").filter(~pl.col("p0") & pl.col("p1")).mean().alias("rr of reached"),
                                 (pl.col("rr1") - pl.col("rr0")).mean().alias("mrr delta")).sort("pool"))
f = pl.read_parquet(V / "formulas.parquet")
print(f.group_by("pool").agg(pl.len(), pl.col("formula_ok").mean().alias("production formula right"),
                             pl.col("v13_seconds").median().alias("v13 s median"),
                             pl.col("v13_seconds").quantile(.9).alias("v13 s p90")).sort("pool"))

q = pl.read_parquet(M / "data/tmp/heldout_rehearsal_20261108/strata/per_query.parquet", columns=["qid", "pool", "cls"]
                    ).with_columns(pl.col("qid").cast(pl.Int64))
present = (pl.scan_parquet(M / "data/eval_v2g/pool.parquet").filter(pl.col("is_true")).select(pl.col("qid").cast(pl.Int64))
           .unique().collect().with_columns(present=pl.lit(True)))
conf = (pl.scan_parquet(M / "data/eval_v2g/ranked_v3_frag_hn_nosid.parquet").select(pl.col("qid").cast(pl.Int64), "rank_score")
        .group_by("qid").agg(pl.col("rank_score").top_k(2).alias("top")).collect()
        .with_columns(top1=pl.col("top").list.get(0), margin=pl.col("top").list.get(0) - pl.col("top").list.get(1, null_on_oob=True))
        .drop("top"))
t = q.join(present, on="qid", how="left").with_columns(absent=pl.col("present").is_null()).join(conf, on="qid")


def auc(score: np.ndarray, pos: np.ndarray) -> float:
    """P(a positive scores lower than a negative): low confidence should flag absent truths."""
    r = pl.Series(score).rank("average").to_numpy()
    n1, n0 = pos.sum(), (~pos).sum()
    return float(1 - (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print("\n2. gate: AUC of low confidence for 'truth absent'")
for name, sub in (("e180 queries", t.filter(pl.col("pool") == "e180")), ("all queries", t)):
    a = sub["absent"].to_numpy()
    print(f"  {name}: n {sub.height}, absent {a.mean():.3f}; AUC top1 {auc(sub['top1'].to_numpy(), a):.3f}, "
          f"margin {auc(sub['margin'].fill_null(0).to_numpy(), a):.3f}")
    rows = []
    for frac in (.1, .2, .3, .5):
        for sig in ("top1", "margin"):
            g = sub.sort(pl.col(sig).fill_null(0)).head(int(round(frac * sub.height)))
            rows.append({"gate": frac, "signal": sig, "absent captured": g["absent"].sum() / max(1, a.sum()),
                         "absent share in gate": g["absent"].mean()})
    print(pl.DataFrame(rows))
