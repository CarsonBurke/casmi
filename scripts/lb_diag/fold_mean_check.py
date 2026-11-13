"""H3: does serving's arithmetic mean of five fold scores rank like the held-out fold model?
Scores the frozen A3 shortlist with the full artifact's fold mean (as served) and compares top-1/RR with the OOF
fold scores (oof_scores.py). 4/5 of the mean is in-sample for every query, so this bounds aggregation drift only."""
from pathlib import Path

import numpy as np
import polars as pl

from casmi.poe import load_ranker
from casmi.studies.query_rr import per_query

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_diag_20261108"
r = load_ranker(ROOT / "data/tmp/poe_release_20261107/full/poe_artifact.json")
t = pl.read_parquet(ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet").sort("qid", "ik14")
m = r.score_candidates(t.select(r.required_columns)).rename({"poe_score": "s_mean"})
t = (t.select("qid", "ik14", "is_true").join(m, on=["qid", "ik14"]).join(pl.read_parquet(OUT / "oof_scores.parquet"), on=["qid", "ik14"])
     .join(pl.read_parquet(ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet").select("qid", "pool", "cls"), on="qid")
     .sort("qid", "ik14"))
qid = t["qid"].to_numpy()
starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
tr = t["is_true"].to_numpy()
rr = pl.DataFrame({"qid": qid[starts], "pool": t["pool"].to_numpy()[starts], "cls": t["cls"].to_numpy()[starts],
                   "oof": np.nan_to_num(per_query(starts, tr, t["s_full"].to_numpy())),
                   "mean": np.nan_to_num(per_query(starts, tr, t["s_mean"].to_numpy()))})
top = (t.with_columns(a=pl.col("s_full").rank("ordinal", descending=True).over("qid"),
                      b=pl.col("s_mean").rank("ordinal", descending=True).over("qid")))
agree = top.filter(pl.col("a") == 1).select("qid", "ik14").join(top.filter(pl.col("b") == 1).select("qid", "ik14"), on="qid")
print("top-1 agreement fold-mean vs held-out fold:", float((agree["ik14"] == agree["ik14_right"]).mean()))
print("score corr", float(np.corrcoef(t["s_full"], t["s_mean"])[0, 1]))
print(rr.group_by("pool", "cls").agg(pl.len(), pl.col("oof").mean(), pl.col("mean").mean()).sort("pool", "cls"))
