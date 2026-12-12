"""How much can the offline headline be trusted? Sampling noise and the two unmeasured shifts.

For one ranked candidate table (rank.py --out), the popularity prior and optionally a baseline
ranked table (an ablation), reports:
  noise      the headline with 90 % bootstrap intervals and paired differences to the first score
             (the baseline if given, else the prior); the per-cell effective query counts behind them
  obscurity  the headline at obscurity 0 / 0.5 / 1 (see casmi.eval.report)
  C3 shift   the headline when the C3 cells keep only truths whose nearest COCONUT/LOTUS relative
             (casmi.studies.c3_realism) is below a Tanimoto ceiling: what the score would be if the
             hidden C3 molecules were that novel. Also C3 MRR and candidate recall per similarity band.
Reciprocal ranks are midrank throughout (`casmi.eval.report`'s default, the recorded definition).

    uv run python -m casmi.studies.validation --ranked data/eval_v2/ranked.parquet \
        [--baseline data/eval_v2/ranked_noana.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.eval.report import HEADLINE_POOLS, bootstrap, headlines, prior_score, report, true_ranks
from casmi.metric import MAX_RANK
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]
C3_CEILINGS = (None, 0.9, 0.8, 0.7, 0.6)


def load(ranked: Path, pool: Path, queries: Path, baseline: Path | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    q = read_queries(queries)
    cands = (pl.read_parquet(pool, columns=["qid", "ik14", "pc_literature", "pc_patents", "pc_synonyms"])
             .join(pl.read_parquet(ranked), on=["qid", "ik14"])
             .with_columns(prior_score().alias("prior")))
    if baseline is not None:
        b = pl.read_parquet(baseline).select("qid", "ik14", pl.col("^rank_score.*$").name.map(
            lambda c: c.replace("rank_score", "baseline")))
        cands = cands.join(b, on=["qid", "ik14"], how="left")
    return cands, q


def c3_bands(cands: pl.DataFrame, queries: pl.DataFrame, realism: pl.DataFrame, score: str) -> pl.DataFrame:
    """C3 MRR@25 and candidate recall per (pool, nearest-relative similarity band)."""
    ranks = true_ranks(cands, score)
    return (queries.filter(pl.col("cls") == "C3").select("qid").join(realism.select("qid", "pool", "band"), on="qid")
            .join(ranks, on="qid", how="left")
            .group_by("pool", "band")
            .agg(pl.len().alias("n"), pl.col("rank").is_not_null().mean().alias("recall"),
                 pl.when(pl.col("rank") <= MAX_RANK).then(1.0 / pl.col("rank")).otherwise(0.0).mean().alias("mrr"))
            .sort("pool", "band"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", type=Path, required=True, help="(qid, ik14, is_true, rank_score) from casmi.rank")
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--baseline", type=Path, default=None, help="a second ranked table to compare against (paired)")
    ap.add_argument("--realism", type=Path, default=ROOT / "data/eval_v2/studies/c3_realism.parquet")
    args = ap.parse_args()
    cands, queries = load(args.ranked, args.pool, args.queries, args.baseline)
    realism = pl.read_parquet(args.realism)
    scores = ["prior", "rank_score"] if args.baseline is None else ["baseline", "rank_score", "prior"]
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(12)

    table, _ = report(cands, queries, "rank_score")
    print("cells (rank_score; midrank tie RR, `casmi.eval.report`):")
    print(table.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))))
    print(f"\nnoise: headline (midrank tie RR) with 90 % bootstrap intervals, paired differences to {scores[0]}")
    print(bootstrap(cands, queries, scores))
    print("\nobscurity: headline (midrank tie RR) by obscurity (popularity and library coverage of unseen truths)")
    for s in sorted(scores):
        print(f"  {s}: " + "  ".join(f"{a:g}: {h:.4f}" for a, h in headlines(cands, queries, s).items()))
    print("\nC3 shift: C3 MRR (midrank tie RR) and recall by nearest-relative band (rank_score)")
    print(c3_bands(cands, queries, realism, "rank_score"))
    print("\nC3 shift: headline (midrank tie RR) when C3 truths are capped at a nearest-relative similarity")
    rows = []
    for ceiling in C3_CEILINGS:
        q = queries
        if ceiling is not None:
            keep = realism.filter(pl.col("nn_sim") < ceiling)["qid"]
            q = queries.filter((pl.col("cls") != "C3") | pl.col("qid").is_in(keep.implode()))
        b = bootstrap(cands, q, scores).filter(pl.col("score") == "rank_score")
        cols = ["headline", "ci90_lo", "ci90_hi"] + (["diff", "diff_ci90_lo", "diff_ci90_hi"] if args.baseline else [])
        n_c3 = q.filter((pl.col("cls") == "C3") & pl.col("pool").is_in(list(HEADLINE_POOLS))).group_by("pool").len()
        rows.append({"c3_nn_below": ceiling, **{f"n_c3_{p}": n for p, n in n_c3.sort("pool").iter_rows()},
                     **b.select(cols).row(0, named=True)})
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
