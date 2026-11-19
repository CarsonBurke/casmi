"""Summarize matched-pool scores and resample complete formulas to preserve shared rival pools."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def paired(d, first, second, measure="top1"):
    a = d.filter(pl.col("arm") == first).select("qid", "formula", pl.col(measure).alias("a"))
    b = d.filter(pl.col("arm") == second).select("qid", pl.col(measure).alias("b"))
    groups = (
        a.join(b, on="qid", validate="1:1")
        .group_by("formula")
        .agg((pl.col("a") - pl.col("b")).sum().alias("d"), pl.len().alias("n"))
        .sort("formula")
    )
    x, count = groups["d"].to_numpy(), groups["n"].to_numpy()
    if not len(x):
        return
    idx = np.random.default_rng(1119).integers(0, len(x), (2000, len(x)))
    boot = x[idx].sum(1) / count[idx].sum(1)
    return len(x), sum(count.tolist()), (x.sum() / count.sum()), *np.quantile(boot, [0.025, 0.975])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    formula = pl.read_parquet(args.data / "corpus/structures.parquet", columns=["mol_id", "formula"]).rename(
        {"mol_id": "qid"}
    )
    d = (
        pl.read_parquet(args.out / "question_ranks.parquet")
        .join(formula, on="qid")
        .with_columns(
            partition=pl.when(pl.col("cell").str.starts_with("mate"))
            .then(pl.lit("confirm"))
            .otherwise(pl.lit("primary"))
        )
    )
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_width_chars(140)
    agg = [pl.len().alias("queries"), pl.col("top1").mean(), pl.col("rr").mean(), pl.col("keys").median()]
    print(d.group_by("partition", "pool", "arm").agg(agg).sort("partition", "pool", "arm"))
    contrasts = []
    for (part, pool), g in d.group_by("partition", "pool"):
        for a, b in [
            ("joint8", "tree8"),
            ("joint8", "PMI"),
            ("joint8", "joint_swap"),
            ("joint8", "bernoulli_flat"),
            ("tree8", "swapped"),
            ("tree8", "marginal_tree"),
            ("bernoulli_tree", "bernoulli_flat"),
            ("bernoulli_flat", "bernoulli_swap"),
            ("tree8", "reference"),
        ]:
            for m in ("top1", "rr"):
                row = paired(g, a, b, m)
                if row:
                    nform, nq, diff, lo, hi = row
                    contrasts.append(
                        dict(
                            partition=part,
                            pool=pool,
                            a=a,
                            b=b,
                            metric=m,
                            formulas=nform,
                            n=nq,
                            diff=diff,
                            lo=lo,
                            hi=hi,
                        )
                    )
    pl.DataFrame(contrasts).sort("partition", "pool", "a", "b", "metric").write_parquet(
        args.out / "question_contrasts.parquet"
    )
    series = pl.read_parquet(
        args.data / "tmp/aligned_20261116/agents/novel-eval/realc3_series.parquet",
        columns=["mol_id", "cluster"],
    ).rename({"mol_id": "qid"})
    cluster_ranks = d.filter(pl.col("pool") == "bucket").join(series, on="qid", validate="m:1")
    cluster_ranks.group_by("partition", "arm", "cluster").agg(agg).sort(
        "partition", "arm", "cluster"
    ).write_parquet(args.out / "question_clusters.parquet")
    overall = d.group_by("partition", "pool", "arm").agg(agg).sort("partition", "pool", "arm")
    cells = d.group_by("cell", "pool", "arm").agg(agg).sort("cell", "pool", "arm")
    overall.write_parquet(args.out / "question_summary.parquet")
    cells.write_parquet(args.out / "question_cells.parquet")


if __name__ == "__main__":
    main()
