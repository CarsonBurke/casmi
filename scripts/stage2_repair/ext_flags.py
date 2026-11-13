"""Membership of each A3-shortlist row in the newly allowed curated DBs (HMDB, ChEBI, LIPID MAPS, NPAtlas).

Uses the serving join (`casmi.data.curated.flags`). C3 truths are absent from every database by the
simulation's definition, so their flags are forced False (otherwise the flags would leak C3 truths: the
survey finds 82 of 97 np/C3 truths in HMDB).
"""
import sys

import polars as pl

from casmi.data import curated
from casmi.studies import poe

t = pl.read_parquet(poe.SHORT, columns=["qid", "ik14", "is_true"])
q = pl.read_parquet(poe.QUERIES, columns=["qid", "cls"])
truth_c3 = t.join(q, on="qid", how="left").select(pl.col("is_true") & (pl.col("cls") == "C3"))["is_true"]
out = curated.flags(t).with_columns([pl.col(f) & ~truth_c3 for f in curated.SOURCES])
summary = (out.with_columns(t["is_true"], cls=t.join(q, on="qid", how="left")["cls"])
           .group_by("cls", "is_true").agg([pl.col(f).mean() for f in curated.SOURCES]).sort("cls", "is_true"))
print(summary)
out.write_parquet(sys.argv[1])
