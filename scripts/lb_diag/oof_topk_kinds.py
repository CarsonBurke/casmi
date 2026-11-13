"""Top-1/5/25 provenance shares per (pool, cls) for A3, P6full and P6rf on the frozen shortlist (OOF scores),
to compare with the served visible CSV (visible_vs_oof.json). Writes oof_topk_kinds.parquet."""
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_diag_20261108"
cols = ["qid", "ik14", "is_true", "in_pubchem", "in_coconut", "in_lotus", "generated", "guided", "rank_score"]
t = (pl.read_parquet(ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet", columns=cols)
     .with_columns(pl.col(c).fill_null(False) for c in cols[3:8])
     .join(pl.read_parquet(OUT / "oof_scores.parquet").select("qid", "ik14", "s_full", "s_rf"), on=["qid", "ik14"])
     .join(pl.read_parquet(ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet").select("qid", "pool", "cls"), on="qid")
     .with_columns(kind=pl.when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("npdb"))
                   .when(pl.col("in_pubchem")).then(pl.lit("pubchem_only"))
                   .when(~pl.col("generated")).then(pl.lit("guided_only")).otherwise(pl.lit("nodb_edit"))))
rows = []
for arm, s in (("A3", "rank_score"), ("P6full", "s_full"), ("P6rf", "s_rf")):
    r = t.with_columns(r=pl.col(s).rank("ordinal", descending=True).over("qid"))
    for k in (1, 5, 25):
        g = (r.filter(pl.col("r") <= k).group_by("pool", "cls").agg(
            guided_only=(pl.col("kind") == "guided_only").mean(), nodb_edit=(pl.col("kind") == "nodb_edit").mean(),
            pubchem_only=(pl.col("kind") == "pubchem_only").mean(), npdb=(pl.col("kind") == "npdb").mean(),
            truth=pl.col("is_true").mean()))
        rows.append(g.with_columns(arm=pl.lit(arm), k=pl.lit(k)))
out = pl.concat(rows).sort("pool", "cls", "k", "arm")
out.write_parquet(OUT / "oof_topk_kinds.parquet")
pl.Config.set_tbl_rows(100)
print(out.filter(pl.col("cls") == "C2"))
print(t.group_by("pool", "cls").agg(guided_only_rows=(pl.col("kind") == "guided_only").mean()).sort("pool", "cls"))
