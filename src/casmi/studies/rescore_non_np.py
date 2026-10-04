"""Out-of-fold scores of a saved ranker with each query's truths cleared of NP-database membership.

`casmi.rank` writes `rank_score_non_np` only for rankers trained after the clearing was added. The
leaderboard-scored rankers (`ranker_v2`, LB 0.318; `ranker_v2_e7`, LB 0.325) predate it, so their
behaviour on popular non-member truths, which the LB calibration (`casmi.studies.lb_calibration`) needs,
is unknown. This re-predicts them with their saved fold boosters, block by block (memory-bounded):
each query is scored by the booster of its own fold (the fold assignment of `casmi.rank.fit_oof`, seed 0),
as is and after `casmi.rank.as_non_np`. The as-is scores must reproduce the ranked table (checked).

Writes per-query expected reciprocal ranks (`casmi.studies.query_rr.expected_rr`): `{name}` and
`{name}_clr`.

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.rescore_non_np --name e7 \
        --ranker data/models/ranker_v2_e7 --ranked data/eval_v2/ranked_e7.parquet \
        --scores data/eval_v2/scores/inv_e7.parquet data/eval_v2/scores/library.parquet \
                 data/eval_v2/scores/analogs.parquet --out e7_clr.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.rank import as_non_np, features
from casmi.studies.query_rr import per_query

ROOT = Path(__file__).resolve().parents[3]
DROP = {"smiles", "coconut_id", "np_superclass", "np_class", "edit_name", "lib_mol_id"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ranker", type=Path, required=True, help="directory of fold boosters (fold0.txt ...)")
    ap.add_argument("--ranked", type=Path, required=True, help="the ranker's OOF table, to check the fold mapping")
    ap.add_argument("--scores", type=Path, nargs="+", required=True)
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--pools", nargs="*", default=["np", "pub"])
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    boosters = [lgb.Booster(model_file=str(f)) for f in sorted(args.ranker.glob("fold*.txt"))]
    names = boosters[0].feature_name()
    folds = len(boosters)
    all_q = pl.scan_parquet(args.pool).select(pl.col("qid").unique()).collect()["qid"].sort().to_numpy()
    fold_of = dict(zip(all_q.tolist(), (np.random.default_rng(0).permutation(len(all_q)) % folds).tolist(), strict=True))

    queries = pl.read_parquet(args.queries).with_row_index("qid").filter(pl.col("pool").is_in(args.pools))
    member_q = (pl.scan_parquet(args.pool).filter(pl.col("is_true") & (pl.col("in_coconut") | pl.col("in_lotus"))
                                                  & pl.col("in_pubchem"))
                .select("qid").unique().collect()["qid"])
    todo = np.intersect1d(queries["qid"].to_numpy(), member_q.to_numpy())
    print(f"{args.name}: {len(todo)} member-truth queries in {args.pools}", flush=True)
    cols = [c for c in pl.read_parquet_schema(args.pool) if c not in DROP]
    out_q, out_rr, out_clr, max_dev = [], [], [], 0.0
    for i in range(0, len(todo), args.block):
        block = todo[i: i + args.block].tolist()
        lf = pl.scan_parquet(args.pool).select(cols).filter(pl.col("qid").is_in(block))
        for s in args.scores:
            lf = lf.join(pl.scan_parquet(s).filter(pl.col("qid").is_in(block)), on=["qid", "ik14"], how="left")
        cands = lf.collect().sort("qid", "ik14")
        ref = (pl.scan_parquet(args.ranked).filter(pl.col("qid").is_in(block)).select("qid", "ik14", "rank_score")
               .collect())
        q = cands["qid"].to_numpy()
        fold = np.array([fold_of[x] for x in q])
        starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
        is_true = cands["is_true"].to_numpy()
        scored = []
        for variant in (cands, as_non_np(cands)):
            x = features(variant)[0].select(names).to_numpy()
            s = np.empty(len(q))
            for f in range(folds):
                m = fold == f
                if m.any():
                    s[m] = boosters[f].predict(x[m], num_threads=args.threads)
            scored.append(s)
            del x
        chk = cands.select("qid", "ik14").with_columns(pl.Series("s", scored[0])).join(ref, on=["qid", "ik14"])
        max_dev = max(max_dev, float((chk["s"] - chk["rank_score"]).abs().max()))
        out_q.append(q[starts])
        out_rr.append(per_query(starts, is_true, scored[0]))
        out_clr.append(per_query(starts, is_true, scored[1]))
        print(f"  {i + len(block)}/{len(todo)} queries; max |as-is - ranked table| so far {max_dev:.2e}", flush=True)
    assert max_dev < 1e-6, f"as-is scores do not reproduce {args.ranked}: fold mapping or inputs differ ({max_dev})"
    res = pl.DataFrame({"qid": np.concatenate(out_q), args.name: np.concatenate(out_rr),
                        f"{args.name}_clr": np.concatenate(out_clr)}).with_columns(pl.col(args.name, f"{args.name}_clr").fill_nan(0.0))
    res.write_parquet(args.out)
    print(res.join(queries.select("qid", "pool", "cls"), on="qid").group_by("pool", "cls")
          .agg(pl.len(), pl.col(args.name, f"{args.name}_clr").mean()).sort("pool", "cls"))


if __name__ == "__main__":
    main()
