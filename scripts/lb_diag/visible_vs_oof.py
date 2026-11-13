"""H3: the served visible CSV against the same molecules' OOF ranks on the frozen A3 shortlist, and the
provenance of what the served kernel put on top (from the label-free 400-query preparation pool).

Writes data/tmp/lb_diag_20261108/visible_vs_oof.{parquet,json}.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import metric_key
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_diag_20261108"
PREP = ROOT / "data/tmp/poe_release_20261107/phases/prepare"


def main() -> None:
    truth = pl.read_parquet(OUT / "visible_truth.parquet")
    truth = truth.with_columns(key=pl.col("normalized_smiles").map_elements(metric_key, return_dtype=pl.String))
    sub = pl.read_csv(OUT / "poe_out/submission.csv")
    long = (sub.with_columns(pl.col("smiles").str.split(";")).explode("smiles")
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("molecule_id")))
    keys = {s: metric_key(s) for s in long["smiles"].unique().to_list()}
    long = long.with_columns(key=pl.col("smiles").replace_strict(keys, return_dtype=pl.String))
    vq = pl.read_parquet(PREP / "queries.parquet").select("qid", "molecule_id")
    pool = pl.read_parquet(PREP / "pool.parquet", columns=["qid", "ik14", "in_pubchem", "in_coconut", "in_lotus", "generated",
                                                           "n_routes", "pc_literature"])
    long = (long.join(vq, on="molecule_id").join(pool, left_on=["qid", "key"], right_on=["qid", "ik14"], how="left")
            .join(truth.select("molecule_id", pl.col("key").alias("tkey")), on="molecule_id", how="left")
            .with_columns(is_true=pl.col("key") == pl.col("tkey"),
                          kind=pl.when(pl.col("in_pubchem").is_null()).then(pl.lit("guided_only_new"))
                          .when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("npdb"))
                          .when(pl.col("in_pubchem")).then(pl.lit("pubchem_only")).otherwise(pl.lit("nodb_edit"))))
    rr = long.group_by("molecule_id").agg(vis_rr=pl.when(pl.col("is_true")).then(1.0 / pl.col("rank")).max().fill_null(0.0))
    # Truth presence in the prepared base pool (before guided generation).
    tp = (vq.join(truth.select("molecule_id", "key"), on="molecule_id")
          .join(pool.select("qid", "ik14", "in_pubchem", "generated"), left_on=["qid", "key"], right_on=["qid", "ik14"], how="left")
          .group_by("molecule_id").agg(truth_in_pool=pl.col("in_pubchem").is_not_null().any()))
    # Same molecules in the eval: e180 queries keyed by ik14.
    q = read_queries(ROOT / "data/splits/queries.parquet").filter(pl.col("pool") == "e180").select("qid", "key", "cls")
    oof = pl.read_parquet(OUT / "oof_query_rr.parquet").select("qid", "A3", "P6full", "P6rf")
    w1 = pl.read_parquet(ROOT / "data/tmp/v12/judge_check.parquet").select("qid", "W1bag")
    m = (truth.select("molecule_id", "key").join(rr, on="molecule_id").join(tp, on="molecule_id")
         .join(q.with_columns(pl.col("qid").cast(pl.UInt32)), on="key", how="left")
         .join(oof, on="qid", how="left").join(w1.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid", how="left"))
    m.write_parquet(OUT / "visible_vs_oof.parquet")
    res = {"n": m.height, "matched_e180_query": int(m["qid"].is_not_null().sum()),
           "visible_mrr": float(m["vis_rr"].mean()), "visible_top1": float((m["vis_rr"] == 1).mean()),
           "truth_in_base_pool": float(m["truth_in_pool"].mean())}
    mm = m.filter(pl.col("qid").is_not_null())
    res["matched"] = {c: float(mm[c].mean()) for c in ("vis_rr", "A3", "P6full", "P6rf", "W1bag")}
    res["matched_by_cls"] = mm.group_by("cls").agg(pl.len(), *[pl.col(c).mean() for c in ("vis_rr", "A3", "P6full", "P6rf", "W1bag")]).sort("cls").to_dicts()
    res["corr_vis_P6full"] = float(np.corrcoef(mm["vis_rr"], mm["P6full"])[0, 1])
    top1 = long.filter(pl.col("rank") == 1)
    res["top1_kind"] = top1.group_by("kind", "is_true").len().sort("kind", "is_true").to_dicts()
    res["top5_kind"] = long.filter(pl.col("rank") <= 5).group_by("kind").len().sort("kind").to_dicts()
    res["top25_kind"] = long.group_by("kind").len().sort("kind").to_dicts()
    (OUT / "visible_vs_oof.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
