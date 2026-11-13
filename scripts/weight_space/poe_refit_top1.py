"""Top-1 provenance share per cell (incl. zero-weight e180) for the served full PoE and an LB-weighted refit,
both OOF on the A3 shortlist. The refit's thetas are placed in the served artifact (same fold statistics)."""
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
meta = t.select("qid", "ik14", "is_true", *[pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus", "generated", "guided")]).join(q, on="qid", how="left", maintain_order="left")
fold = meta["fold"].to_numpy()
meta = meta.with_columns(kind=pl.when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("npdb"))
                         .when(pl.col("in_pubchem")).then(pl.lit("pubchem_only"))
                         .when(~pl.col("generated")).then(pl.lit("guided_only")).otherwise(pl.lit("nodb_edit")))
rows = []
for name, m in ((art, man), (tag, alt)):
    _, s, _ = contributions(PoERanker(m), t, fold)
    top = meta.with_columns(s=s).filter(pl.col("s") == pl.col("s").max().over("qid")).unique("qid")
    g = top.group_by("pool", "cls").agg(n=pl.len(), truth=pl.col("is_true").mean(),
                                        **{k: (pl.col("kind") == k).mean() for k in ("npdb", "pubchem_only", "guided_only", "nodb_edit")})
    rows.append(g.with_columns(arm=pl.lit(name)))
out = pl.concat(rows).sort("pool", "cls", "arm")
with pl.Config(tbl_rows=40, tbl_cols=12, float_precision=3):
    print(out)
out.write_parquet(OUT / f"refit_top1_{tag}.parquet")
