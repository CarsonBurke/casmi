"""Provenance prior of the PoE: per candidate kind, the database+route families' contribution relative to the
query mean, against the evidence families' contribution, on the A3 shortlist (OOF, as-is). Reads contrib_*.npy
from poe_read.py."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from scripts.weight_space.poe_read import PoERanker
from scripts.weight_space.poe_read import ARTIFACTS, FOLDS, OUT, QUERIES, SHORT, family

t = (pl.read_parquet(SHORT, columns=["qid", "ik14", "is_true", "in_pubchem", "in_coconut", "in_lotus", "generated",
                                     "guided"]).sort("qid", "ik14")
     .with_columns(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus", "generated", "guided"))
     .join(pl.read_parquet(QUERIES).select("qid", "pool", "cls"), on="qid", how="left", maintain_order="left")
     .with_columns(kind=pl.when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("npdb"))
                   .when(pl.col("in_pubchem")).then(pl.lit("pubchem_only"))
                   .when(~pl.col("generated")).then(pl.lit("guided_only")).otherwise(pl.lit("nodb_edit"))))
out = {}
for tag, path in ARTIFACTS.items():
    r = PoERanker.load(path)
    names = r.continuous + r.flags
    C = np.load(OUT / f"contrib_{tag}.npy")
    fam = np.array([family(n) for n in names])
    prior = C[:, np.isin(fam, ["db_prior", "route"])].sum(1)
    evid = C[:, ~np.isin(fam, ["db_prior", "route"])].sum(1)
    d = t.with_columns(prior=prior, evid=evid, s=prior + evid)
    d = d.with_columns([(pl.col(c) - pl.col(c).mean().over("qid")).alias(c + "_rel") for c in ("prior", "evid")]
                       + [pl.col("s").rank("ordinal", descending=True).over("qid").alias("rank")])
    g = (d.group_by("cls", "kind").agg(rows=pl.len(), truth_rate=pl.col("is_true").mean() * 1000,
                                       prior_rel=pl.col("prior_rel").mean(), evid_rel=pl.col("evid_rel").mean(),
                                       top1_rows=(pl.col("rank") == 1).sum(),
                                       truth_prior_rel=pl.col("prior_rel").filter(pl.col("is_true")).mean())
         .sort("cls", "kind"))
    out[tag] = g.to_dicts()
    with pl.Config(tbl_rows=40, tbl_cols=12):
        print(tag); print(g)
(OUT / "provenance_prior.json").write_text(json.dumps(out, indent=1))
