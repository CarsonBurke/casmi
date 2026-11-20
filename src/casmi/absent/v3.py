"""Reach ceiling on bench v3 dev's catalogue-absent (C3) queries, per proposal source.

Sources (one ranked list per query):
- `c2w`: served c2's distinct writes from 512 draws at W1's first formula, by sampled score (eval_lists v1 `written`,
  `w_rank`);
- `c2t`: the same writer's 512 draws at the truth formula (`runs/aligned/c2/reach`, best first): the formula oracle;
- `w1`: the W1 roster (retrieval, NP-seed and guided edits) by its weight-2 rank (`incumbent_rank`);
- `lib`: library spectral analogues, top 8 by entropy similarity, from an index without the eval molecules
  (`data/tmp/judge_analog_20261119/eval/donors.parquet`).

    python -m casmi.absent.v3 --out data/tmp/writer_20261120/reach_v3 --workers 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.absent.reach import SEEDS_SCHEMA, Truths, ik14s, reach

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
EVAL = DATA / "eval_lists/v1"
BENCH = DATA / "bench/v3/dev"
# runs/ lives beside the shared data/ in the main checkout (a worktree links data/ only).
C2_REACH = DATA.resolve().parent / "runs/aligned/c2/reach/rows.parquet"
DONORS = DATA / "tmp/judge_analog_20261119/eval/donors.parquet"
EDIT_K = {"c2w": 10, "w1": 10, "lib": 8}
NN_BANDS = [0.6, 0.7, 0.85]


def truths(classes: tuple[str, ...], workers: int) -> Truths:
    q = (pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "mol_id", "smiles", "key", "nn_lib"])
         .join(pl.read_parquet(BENCH / "queries.parquet", columns=["qid", "pool", "cls"]), on="qid")
         .filter(pl.col("cls").is_in(classes)))
    q = q.join(ik14s(q["smiles"].to_list(), workers), on="smiles", how="left")
    q = q.with_columns(nn_band=pl.col("nn_lib").cut(NN_BANDS, left_closed=True))
    return Truths(q)


def seeds(t: Truths) -> pl.DataFrame:
    qids = t.frame["qid"].implode()
    rows = pl.read_parquet(EVAL / "rows.parquet",
                           columns=["qid", "source", "issued_smiles", "w_rank", "incumbent_rank"]).filter(
        pl.col("qid").is_in(qids))
    c2w = (rows.filter((pl.col("source") == "written") & pl.col("w_rank").is_not_null())
           .select("qid", source=pl.lit("c2w"), rank="w_rank", smiles="issued_smiles"))
    w1 = (rows.filter((pl.col("source") == "listed") & pl.col("incumbent_rank").is_not_null())
          .select("qid", source=pl.lit("w1"), rank="incumbent_rank", smiles="issued_smiles"))
    c2t = (pl.read_parquet(C2_REACH, columns=["mol_id", "smiles"])
           .join(t.frame.select("qid", "mol_id"), on="mol_id")
           .select("qid", source=pl.lit("c2t"), smiles="smiles")
           .explode("smiles").drop_nulls("smiles")
           .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid")))
    corpus = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "smiles"])
    lib = (pl.read_parquet(DONORS, columns=["qid", "mol_id", "sim"]).filter(pl.col("qid").is_in(qids))
           .join(corpus, on="mol_id").sort("qid", "sim", descending=[False, True])
           .unique(["qid", "mol_id"], maintain_order=True)
           .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
           .select("qid", source=pl.lit("lib"), rank="rank", smiles="smiles"))
    out = pl.concat([f.select(list(SEEDS_SCHEMA)).cast(SEEDS_SCHEMA) for f in (c2w, w1, c2t, lib)])
    return out.sort("qid", "source", "rank").unique(["qid", "source", "smiles"], keep="first", maintain_order=True)


KS = (1, 5, 10, 25, 100, 512)


def summarize(r: pl.DataFrame, t: Truths) -> dict:
    """Share of truths reached per source and mode within rank k, by pool and nn band; plus unions."""
    q = t.frame.select("qid", "pool", "nn_band")
    wide = q
    for src in r["source"].unique().sort():
        part = r.filter(pl.col("source") == src).select(
            "qid", pl.col("direct").alias(f"{src}_direct"),
            pl.when(~pl.col("derivative").fill_null(False)).then("edit1").alias(f"{src}_edit1"),
            pl.col("edit1").alias(f"{src}_edit1_any"), pl.col("edit2").alias(f"{src}_edit2"))
        wide = wide.join(part, on="qid", how="left")
    reached = {}
    for col in [c for c in wide.columns if c not in ("qid", "pool", "nn_band")]:
        for k in KS:
            reached[f"{col}@{k}"] = (pl.col(col) <= k).fill_null(False)
    def union(*names: str) -> pl.Expr:
        e = pl.lit(False)
        for n in names:
            e = e | reached.get(n, pl.lit(False))
        return e
    unions = {
        "now: w1 roster | c2w 512": union("w1_direct@512", "c2w_direct@512"),
        "+ c2w top10 edit1": union("w1_direct@512", "c2w_direct@512", "c2w_edit1@10"),
        "+ w1 top10 edit1": union("w1_direct@512", "c2w_direct@512", "c2w_edit1@10", "w1_edit1@10"),
        "+ lib top8 edit1": union("w1_direct@512", "c2w_direct@512", "c2w_edit1@10", "w1_edit1@10", "lib_edit1@10"),
        "+ all edit2": union("w1_direct@512", "c2w_direct@512", "c2w_edit1@10", "w1_edit1@10", "lib_edit1@10",
                             "c2w_edit2@10", "w1_edit2@10", "lib_edit2@10"),
        "+ c2t 512 (formula oracle)": union("w1_direct@512", "c2w_direct@512", "c2w_edit1@10", "w1_edit1@10",
                                            "lib_edit1@10", "c2w_edit2@10", "w1_edit2@10", "lib_edit2@10",
                                            "c2t_direct@512"),
    }
    cols = {**reached, **unions}
    table = wide.with_columns(**cols)
    out = {}
    for by in (["pool"], ["pool", "nn_band"]):
        g = table.group_by(by).agg(pl.len().alias("n"), *[pl.col(c).mean() for c in cols]).sort(by)
        out["_".join(by)] = g.with_columns(pl.col("nn_band").cast(pl.String) if "nn_band" in by else []).to_dicts()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--classes", default="C3")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        t = truths(tuple(args.classes.split(",")), args.workers)
        s = seeds(t)
        print(s.group_by("source").agg(pl.len(), pl.col("qid").n_unique()), flush=True)
        r = reach(s, t, EDIT_K, args.workers)
        r.write_parquet(args.out / "reach.parquet")
        t.frame.write_parquet(args.out / "truths.parquet")
    summary = summarize(r, t)
    summary["scope"] = scope.report()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
