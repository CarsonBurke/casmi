"""Roster and donor bags of S2o-nbL's stage-2 shortlist (1,371,319 rows over 2,749 bench v3 dev queries), in the
layout bench's packed inverse reader takes, so any inverse checkpoint scores exactly the rows the release-train
contract keys (qid, ik14 unique per row).
usage: shortlist_roster.py DATA OUT_DIR"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt

DATA, OUT = map(Path, sys.argv[1:3])
cands = pl.read_parquet(DATA / "tmp/omnifull_20261120/readout/cands_omni-kin2.parquet", columns=["qid", "ik14", "formula"])
s2 = pl.read_parquet(DATA / "tmp/anatomy_20261120/s2/cands.parquet", columns=["qid", "ik14"])
row = np.load(DATA / "tmp/anatomy_20261120/s2/pool_row.npy")
assert s2.equals(cands.select("qid", "ik14")) and len(row) == len(cands)
pool = pl.read_parquet(DATA / "eval_v2g/pool.parquet", columns=["qid", "ik14", "smiles", "formula"])[row]
assert pool.select("qid", "ik14").equals(cands.select(pl.col("qid").cast(pool["qid"].dtype), "ik14"))
assert pool["formula"].equals(cands["formula"])
roster = cands.select(pl.col("qid").cast(pl.UInt32), "ik14", pool["smiles"], "formula")
assert roster["qid"].is_sorted() and roster.select(pl.struct("qid", "ik14").is_unique().all()).item()
q = pl.read_parquet(DATA / "splits/queries.parquet", columns=["spectra"]).with_row_index("qid")
donors = q.filter(pl.col("qid").is_in(roster["qid"].unique().implode())).select(pl.col("qid").cast(pl.UInt32), "spectra")
check = pl.read_parquet(DATA / "tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np-queries.parquet",
                        columns=["qid", "spectra"])
assert check.join(donors, on="qid", how="left").select((pl.col("spectra") == pl.col("spectra_right")).all()).item()
OUT.mkdir(parents=True, exist_ok=True)
roster.write_parquet(OUT / "roster.parquet")
donors.write_parquet(OUT / "donors.parquet")
receipt.write(OUT / "manifest.json", {"rows": len(roster), "queries": len(donors),
                                      "roster": receipt.file_digest(OUT / "roster.parquet"),
                                      "donors": receipt.file_digest(OUT / "donors.parquet")})
print(len(roster), len(donors), (donors["spectra"].list.len() * 0).sum())
