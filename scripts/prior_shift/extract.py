"""Stage-2 shortlist rows of the LB-scored systems with their held-out scores and the candidate-side prior
attributes `casmi.prior_shift` reads, for the label-shift simulations of `simulate.py` (CPU; saved scores only).

Systems (each the out-of-fold score of the exact production fit an LB entry served, on its own shortlist):
  W1     data/eval_v2g/ranked_v3frag_g_s2 (rank_score; its shortlist is the top 500 of its lifted score)
  A3     data/tmp/a3_artifact_20261025/ranked_mined8x_g_s2_env_fit on the frozen A3 shortlist
  A3bag  the 8-fit bag (rank_score of the frozen A3 shortlist)
  P6     data/tmp/lb_diag_20261108/oof_scores s_full (held-out PoE folds) on the A3 shortlist
  NAME   (--ranked NAME=PATH) any further stack ranked like W1, e.g. a Stage 2 retrained with e180 in its pools

`s` is the as-is score, `s_c` the score with the query's truth NP-database annotations cleared
(`casmi.rank.as_non_np`; differs on truth rows only). Writes <out>/rows_<system>.parquet and <out>/queries.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
FOLDS = ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet"
G = ROOT / "data/eval_v2g"
ATTRS = ["in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided", "n_routes", "guided_routes",
         "pc_literature", "pc_patents", "pc_synonyms", "np_likeness"]
ENV = ["env_np", "env_ratio"]


def write(rows: pl.DataFrame, out: Path, name: str) -> None:
    rows = rows.sort("qid", "ik14")
    assert rows.select(pl.struct("qid", "ik14").is_unique().all()).item()
    rows.write_parquet(out / f"rows_{name}.parquet")
    per = rows.group_by("qid").agg(n=pl.len(), t=pl.col("is_true").sum())
    print(f"{name}: {rows.height} rows, {per.height} queries, truth present {(per['t'] > 0).mean():.3f}", flush=True)


def from_ranked(ranked: Path) -> pl.DataFrame:
    """A ranked eval table with out-of-fold rank_score and rank_score_non_np over the eval_v2g pool: its top 500
    with the pool's attributes and the environment prior."""
    short = (pl.scan_parquet(ranked)
             .filter(pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= 500)
             .select("qid", "ik14", pl.col("rank_score").alias("s"), pl.col("rank_score_non_np").alias("s_c"))
             .collect(engine="streaming"))
    keys = ["qid", "ik14"]
    pool = (pl.scan_parquet(G / "pool.parquet").select(*keys, "is_true", *ATTRS)
            .join(short.lazy().select(keys), on=keys, how="semi").collect(engine="streaming"))
    env = (pl.scan_parquet(G / "scores/envprior.parquet").select(*keys, *ENV)
           .join(short.lazy().select(keys), on=keys, how="semi").collect(engine="streaming"))
    rows = short.join(pool, on=keys, how="left", validate="1:1").join(env, on=keys, how="left", validate="1:1")
    if rows["is_true"].null_count():
        raise ValueError(f"{ranked}: rows outside the eval_v2g pool")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/prior_shift_20261109")
    ap.add_argument("--ranked", nargs="*", default=[], metavar="NAME=PATH",
                    help="further stacks: ranked eval tables with out-of-fold rank_score and rank_score_non_np")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keys = ["qid", "ik14"]

    short = pl.read_parquet(SHORT, columns=[*keys, "is_true", *ATTRS, *ENV, "rank_score", "rank_score_non_np"])
    write(short.rename({"rank_score": "s", "rank_score_non_np": "s_c"}), args.out, "A3bag")
    fit = (pl.scan_parquet(ROOT / "data/tmp/a3_artifact_20261025/ranked_mined8x_g_s2_env_fit.parquet")
           .select(*keys, pl.col("rank_score").alias("s"), pl.col("rank_score_non_np").alias("s_c"))
           .join(short.lazy().select(keys), on=keys, how="semi").collect(engine="streaming"))
    a3 = short.drop("rank_score", "rank_score_non_np").join(fit, on=keys, how="left", validate="1:1")
    assert a3["s"].null_count() == 0
    write(a3, args.out, "A3")
    p6 = pl.read_parquet(ROOT / "data/tmp/lb_diag_20261108/oof_scores.parquet", columns=[*keys, "s_full", "s_full_c"])
    write(short.drop("rank_score", "rank_score_non_np").join(p6.rename({"s_full": "s", "s_full_c": "s_c"}), on=keys,
                                                             how="left", validate="1:1"), args.out, "P6")

    for spec in [f"W1={G / 'ranked_v3frag_g_s2.parquet'}", *args.ranked]:
        name, path = spec.split("=", 1)
        if name in ("A3", "A3bag", "P6"):
            raise ValueError(f"{name} is extracted from its own sources")
        write(from_ranked(Path(path)), args.out, name)

    q = (pl.read_parquet(ROOT / "data/tmp/lb_forensics_20261109/rr.parquet")
         .select(pl.col("qid").cast(pl.UInt32), "pool", "cls", "wh", "truth_pop", "truth_member", "truth_routes", "maxsim_train",
                 "prior", "prior_clr", "np_prior", "np_prior_clr", "np_last", "np_last_clr", "pnov", "pnov_clr")
         .join(pl.read_parquet(FOLDS).select(pl.col("qid").cast(pl.UInt32), pl.col("fold").cast(pl.Int8)), on="qid",
               how="inner"))
    q.write_parquet(args.out / "queries.parquet")
    print(f"queries: {q.height}", flush=True)


if __name__ == "__main__":
    main()
