"""How much W1's generated rows cost its truths' ranks (CPU): bench v3 dev C1/C2 queries (catalogue truths), the
truth's rank among its pool's known rows (in PubChem, COCONUT, LOTUS or the library) against among all of them
(known plus novel: edit products and guided products no database holds), under two scores: W1's stage-1 ranker
(`ranked_v3_frag_hn_nosid` `rank_score`, spectral scores plus non-spectral features) and W1's inverse score alone
(`scores/inv_v3_frag.parquet` `inv_mean`, a spectral embedding score like A0's). A truth with several pool rows
counts at its best. Pools are read in query batches (the whole join outgrows 8 GB).

    w1_gen_dilution.py OUT.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data/eval_v2g"
BENCH = ROOT / "data/bench/v3/dev"
BATCH = 150
KS = (1, 25, 100, 500)
KNOWN = pl.col("in_pubchem") | pl.col("in_coconut") | pl.col("in_lotus") | pl.col("in_library")


def ranks(rows: pl.DataFrame, score: str) -> pl.DataFrame:
    """Per query: the best truth row's score, and the rival rows above it among known rows and among all rows."""
    t = rows.filter("is_true").group_by("qid").agg(ts=pl.col(score).max())
    above = pl.col(score) > pl.col("ts")
    return rows.join(t, on="qid").filter(~pl.col("is_true")).group_by("qid").agg(
        **{f"{score}_known": 1 + (above & pl.col("known")).sum(), f"{score}_all": 1 + above.sum()})


def main(out: Path) -> None:
    q = pl.read_parquet(BENCH / "queries.parquet").filter(pl.col("cls") != "C3").select("qid", "pool", "cls")
    parts = []
    for i in range(0, q.height, BATCH):
        ids = q["qid"].slice(i, BATCH).implode()
        pool = (pl.scan_parquet(EVAL / "pool.parquet").filter(pl.col("qid").is_in(ids))
                .select("qid", "ik14", "is_true", known=KNOWN))
        score = {name: pl.scan_parquet(EVAL / path).filter(pl.col("qid").is_in(ids)).select("qid", "ik14", name)
                 for name, path in (("rank_score", "ranked_v3_frag_hn_nosid.parquet"),
                                    ("inv_mean", "scores/inv_v3_frag.parquet"))}
        rows = (pool.join(score["rank_score"], on=["qid", "ik14"], how="left")
                .join(score["inv_mean"], on=["qid", "ik14"], how="left").collect())
        sizes = rows.group_by("qid").agg(rows=pl.len(), novel=(~pl.col("known")).sum(),
                                         unscored=pl.col("rank_score").is_null().sum() + pl.col("inv_mean").is_null().sum())
        parts.append(sizes.join(ranks(rows, "rank_score"), on="qid").join(ranks(rows, "inv_mean"), on="qid"))
    res = pl.concat(parts).join(q, on="qid")
    res.write_parquet(out)
    print(f"{res.height} of {q.height} queries with a scored truth; rows unscored by either score: "
          f"{int(res['unscored'].sum())}")
    print(res.group_by("pool", "cls").agg(n=pl.len(), rows=pl.col("rows").median(), novel=pl.col("novel").median())
          .sort("pool", "cls"))
    for score in ("rank_score", "inv_mean"):
        print(f"{score}: recall@K among known rows / among all rows")
        print(res.group_by("pool", "cls").agg(n=pl.len(), **{
            f"@{k}": pl.format("{} / {}", *[(pl.col(f"{score}_{c}") <= k).mean().round(3).cast(pl.String)
                                            for c in ("known", "all")]) for k in KS})
              .sort("pool", "cls"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
