"""Does `metric_key` (stereo stripped before tautomer canonicalisation) ever disagree with the competition scorer's key
(`scorer_key`: stereo kept) where it matters: on S2o-nbL's top-5 answers on bench v3 dev (the lead's low-priority audit,
d619e16c)?

Two counts, over each query's top 5 distinct metric keys by the ranker lab's incumbent (`inc` at 600 rounds, out of fold;
the issued drawing of a key is its best-scored row):
  split   answer keys whose shortlist drawings carry more than one scorer key (the issued drawing then decides how
          the scorer keys the answer);
  miss    queries whose truth's metric key is answered, but whose issued drawing's scorer key is not the truth
          SMILES's scorer key: the scorer would give that hit nothing. Their RR is the loss, read by pool.

usage: scorer_key_audit.py OUT_DIR [--workers 4]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
LAB = DATA / "tmp/ranker_20261121"
ROSTER = DATA / "tmp/inverse2_20261121/shortlist/roster.parquet"
TOP = 5


def keys(smiles: list[str]) -> list[str | None]:
    from casmi.chem import scorer_key

    return [scorer_key(s) for s in smiles]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    import numpy as np
    import polars as pl

    rows = pl.read_parquet(LAB / "rows_full.parquet", columns=["qid", "ik14", "mkey", "is_true"])
    roster = pl.read_parquet(ROSTER, columns=["qid", "ik14", "smiles"])
    assert rows.select("qid", "ik14").equals(roster.select(pl.col("qid").cast(rows["qid"].dtype), "ik14"))
    fit = json.loads((LAB / "arms/inc/fit.json").read_text())
    score = np.load(LAB / "arms/inc/oof.npy", mmap_mode="r")[fit["ladder"].index(600)]
    t = rows.with_columns(roster["smiles"], score=pl.Series(np.asarray(score)), row=pl.int_range(pl.len()))
    t = t.filter(pl.col("mkey") != "")
    # each key's issued drawing: its best-scored row; then each query's top keys
    issued = t.sort("score", descending=True).unique(["qid", "mkey"], keep="first", maintain_order=True)
    top = issued.with_columns(rank=pl.col("score").rank("ordinal", descending=True).over("qid")).filter(
        pl.col("rank") <= TOP)
    drawings = t.join(top.select("qid", "mkey"), on=["qid", "mkey"])  # every shortlist drawing of an answered key
    q = pl.read_parquet(LAB / "queries.parquet", columns=["qid", "pool", "member", "smiles", "truth_key"]).with_columns(
        pl.col("qid").cast(rows["qid"].dtype))

    todo = pl.concat([drawings["smiles"], q["smiles"].drop_nulls()]).unique().to_list()
    chunks = [todo[i::args.workers * 8] for i in range(args.workers * 8)]
    with ProcessPoolExecutor(args.workers) as pool:
        table = dict(zip((s for c in chunks for s in c), (k for ks in pool.map(keys, chunks) for k in ks)))
    sk = lambda c: pl.col(c).replace_strict(table, default=None, return_dtype=pl.String)  # noqa: E731

    drawings = drawings.with_columns(skey=sk("smiles"))
    split = drawings.group_by("qid", "mkey").agg(pl.col("skey").n_unique().alias("n")).filter(pl.col("n") > 1)
    hits = top.filter(pl.col("is_true")).with_columns(skey=sk("smiles")).join(
        q.with_columns(truth_skey=sk("smiles")).select("qid", "pool", "member", "truth_skey"), on="qid")
    miss = hits.filter(pl.col("skey") != pl.col("truth_skey"))
    by_pool = (q.group_by("pool").len("queries")
               .join(hits.group_by("pool").agg(pl.len().alias("hits")), on="pool", how="left")
               .join(miss.group_by("pool").agg(pl.len().alias("misses"), (1 / pl.col("rank")).sum().alias("rr_lost")),
                     on="pool", how="left")
               .with_columns(pl.col("rr_lost").fill_null(0) / pl.col("queries")).sort("pool"))
    report = {"answer_keys": top.height, "split_answer_keys": split.height, "hits": hits.height, "misses": miss.height,
              "by_pool": by_pool.to_dicts(), "structures_keyed": len(todo),
              "miss_rows": miss.select("qid", "pool", "rank", "smiles", "skey", "truth_skey").to_dicts()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "miss_rows"}, indent=1))


if __name__ == "__main__":
    main()
