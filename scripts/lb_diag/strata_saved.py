"""Route-count strata (incl. e180) for saved PoE OOF RR arrays, against A3's bag on the same lists."""
import sys
import numpy as np
import polars as pl
from casmi.studies import poe

t = pl.read_parquet(poe.SHORT).sort("qid", "ik14")
q = (pl.read_parquet(poe.QUERIES).with_columns(pl.col("wh").fill_null(0.0))
     .join(pl.read_parquet(poe.FOLDS), on="qid", how="inner").sort("qid"))
qids = q["qid"].to_numpy()
L = poe.Lists(t["qid"].to_numpy(), t["is_true"].to_numpy(), qids)
ref = poe.a3_rr(t, L)
routes = poe.route_count(t, qids)
for path in sys.argv[1:]:
    rr = np.load(path)
    print("==", path, "headline", float(q["wh"].to_numpy() @ rr))
    for k, v in poe.strata(q, routes, rr, ref).items():
        print(f"   {k:24s} n {v['n']:4d} arm {v['arm']:.4f} A3 {v['ref']:.4f} {v['delta']:+.4f}")
