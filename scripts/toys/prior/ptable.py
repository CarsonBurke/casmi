"""toy-observe's confusion model as a table: per (relation, Tanimoto band), the e180 per-pair probability that a
same-formula rival is placed above the truth at replicate fidelity (not-bad queries, near copies dropped), single
spectrum (`p1`) and per-molecule multi-CE (`pm`). Far rivals (< .3) are 0 and the bad-query share pi multiplies
RR by (1 - pi) downstream. Built by toy-observe's own functions on its measured margins (ceiling.py)."""

import json
from pathlib import Path

import polars as pl
from ceiling import classify, multi_ratio, table

D = "data/tmp/toys_20261119/observe/"
OUT = "data/tmp/toys_20261119/prior/"

if __name__ == "__main__":
    m = classify(pl.read_parquet(D + "measured.parquet"))
    pi = m.filter(pl.col("nfar") >= 5, pl.col("lg") == "e180 timsTOF")
    pi = pi.filter("bad")["q"].n_unique() / pi["q"].n_unique()
    single = table(m, "e180 timsTOF").rename({"p": "p1"})
    multi = table(m, "e180 timsTOF", multi_ratio(m).select("band", "mratio")).rename({"p": "pm"})
    t = single.join(multi.select("relation", "band", "pm"), on=["relation", "band"])
    t.write_parquet(OUT + "ptable.parquet")
    Path(OUT + "ptable.json").write_text(json.dumps({"pi_e180": pi}))
    print("pi", pi)
    print(t.sort("relation", "band"))
