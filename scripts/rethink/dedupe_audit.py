"""Offline W1 RR with and without metric-key dedupe (the served submission dedupes; ranked_* readouts do not).
Prediction: dedupe raises offline MRR by .01-.03 in pub/np C2. Cost: top-60 rows/query (~165k), keys mostly cached,
< .05 CPU-h; peak RSS: earlier full-sort pattern took 8 GB, here per-pool top_k, predict ~3 GB.
Run 1 (group_by top_k over the whole table): 7.4 GB, a defect. Run 2 (streamed row groups): predict 0.6-1.0 GB."""
import polars as pl
from stream import rows_for, top_k

from casmi.eval.candidates import metric_keys
from casmi.usage import Scope, process

R = "/home/marvin/Documents/repositories/casmi"
def main():
    sc = Scope()
    q = pl.read_parquet(f"{R}/data/splits/queries.parquet").with_row_index("qid").select(
        pl.col("qid").cast(pl.UInt32), "pool", "cls", pl.col("key").alias("true_key"))
    top = top_k(f"{R}/data/eval_v2g/ranked_v3frag_g_s2.parquet", 60, "rank_score", ["ik14"])
    pool = rows_for(f"{R}/data/eval_v2g/pool.parquet", top, ["smiles"])
    top = top.join(pool, on=["qid", "ik14"], how="left")
    keys = metric_keys(top["smiles"].drop_nulls().unique().to_list(), workers=8)
    top = (top.join(keys, on="smiles", how="left").join(q, on="qid")
           .sort(["qid", "rank_score", "ik14"], descending=[False, True, False]))
    def rr(t):
        t = t.with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
        h = t.filter((pl.col("key") == pl.col("true_key")) & (pl.col("rank") <= 25)).group_by("qid").agg(pl.col("rank").min())
        return q.select("qid", "pool", "cls").join(h.with_columns(rr=1 / pl.col("rank")), on="qid", how="left").fill_null(0)
    raw = rr(top.with_columns(pl.col("key").fill_null(pl.col("ik14"))))
    ded = rr(top.with_columns(pl.col("key").fill_null(pl.col("ik14"))).unique(["qid", "key"], keep="first", maintain_order=True))
    dup = top.group_by("qid").agg((pl.len() - pl.col("key").n_unique()).alias("dups"))
    out = raw.rename({"rr": "rr_raw"}).join(ded.select("qid", pl.col("rr").alias("rr_dedupe")), on="qid")
    print(out.group_by("pool", "cls").agg(pl.len(), pl.col("rr_raw").mean(), pl.col("rr_dedupe").mean(),
          (pl.col("rr_dedupe") > pl.col("rr_raw")).sum().alias("improved")).sort("pool", "cls"))
    print("dup rows in top-60:", dup["dups"].sum(), "queries with dups:", (dup["dups"] > 0).sum())
    out.write_parquet(f"{R}/data/tmp/rethink_20261120/dedupe_audit.parquet")
    print(process(), sc.report())
if __name__ == "__main__":
    main()
