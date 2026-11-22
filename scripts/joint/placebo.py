"""Placebo links for the oracle: each real directed link (qid -> neighbour, score, label) of an np C2 query is kept with
its score and label, but the neighbour is replaced by a random other np-ex query that is not linked to qid at all
(modified cosine < .5). Same neighbour counts and thresholds; only relatedness is removed."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from oracle import DATA, directed_links

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
links = directed_links()
np_q = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet").filter(pl.col("pool") == "np")["qid"].to_numpy().astype(np.int64)
linked = links.group_by("qid").agg("neighbour")
lk = {q: set(n) for q, n in linked.iter_rows()}
rows = []
for q, nb, score, label in links.iter_rows():
    pool = np.setdiff1d(np_q, np.fromiter(lk[q] | {q}, np.int64))
    rows.append((q, int(rng.choice(pool)), score, label))
pl.DataFrame(rows, schema={"qid": pl.Int64, "neighbour": pl.Int64, "score": pl.Float32, "label": pl.Int64}, orient="row").write_parquet(args.out)
