"""How much a forward score adds to the inverse score on a shortlist: does it rescue the inverse's misses?

Stage 2 orders mostly same-formula candidates (`casmi.studies.loss_budget`), so per query the truth is
ranked among its shortlisted isomers by each score. Reported per world: the share of queries whose truth
each forward score ranks first, that share among the queries the inverse score misses, and the mean
within-query correlation of the forward and inverse ranks. A forward score that only agrees with the
inverse adds little to stage 2 however good it is alone.

    CUDA_VISIBLE_DEVICES= python -m casmi.studies.fwd_complement --inverse data/eval_v2/scores/inv_mt_noclip.parquet \\
        --forward data/eval_v2/scores/fwdv2_on_noclip.parquet:fwd_ll data/eval_v2/scores/fwd_mt_noclip.parquet:fwd_ll
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
KEYS = ["qid", "ik14"]


def isomer_ranks(pool: Path, inverse: Path, inv_col: str, forward: list[tuple[Path, str]]) -> tuple[pl.DataFrame, list[str]]:
    """The rows of every forward table (the shortlist) of the truth's formula, with each score's rank within
    its query (1 best; ties by order); the score names."""
    names = [f"{p.stem}:{c}" for p, c in forward]
    d = pl.scan_parquet(forward[0][0]).select(KEYS)
    d = d.join(pl.scan_parquet(pool).select(*KEYS, "formula", "is_true"), on=KEYS)
    d = d.join(pl.scan_parquet(inverse).select(*KEYS, pl.col(inv_col).alias("inv")), on=KEYS)
    for (p, c), n in zip(forward, names, strict=True):
        # Unscored rows (NaN or null) rank last.
        d = d.join(pl.scan_parquet(p).select(*KEYS, pl.col(c).fill_nan(None).fill_null(-1e30).alias(n)), on=KEYS)
    d = d.collect()
    truth = d.filter(pl.col("is_true")).group_by("qid").agg(pl.col("formula").first().alias("truth_formula"))
    d = d.join(truth, on="qid").filter(pl.col("formula") == pl.col("truth_formula"))
    return d.with_columns(pl.col(c).rank("ordinal", descending=True).over("qid").alias(f"r_{c}") for c in ["inv", *names]), names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inverse", type=Path, required=True)
    ap.add_argument("--inv-col", default="joint_mean")
    ap.add_argument("--forward", nargs="+", required=True, help="path:column, the first table's rows define the shortlist")
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    args = ap.parse_args()
    forward = [(Path(x.rsplit(":", 1)[0]), x.rsplit(":", 1)[1]) for x in args.forward]
    d, names = isomer_ranks(args.pool, args.inverse, args.inv_col, forward)
    q = read_queries(args.queries).select(pl.col("qid").cast(d["qid"].dtype), "pool")
    truth = d.filter(pl.col("is_true")).join(q, on="qid")
    corr = d.group_by("qid").agg(pl.corr("r_inv", f"r_{n}").alias(n) for n in names).join(q, on="qid")
    rows = []
    for world, t in truth.group_by("pool", maintain_order=True):
        miss = t.filter(pl.col("r_inv") > 1)
        c = corr.filter(pl.col("pool") == world[0])
        for n in names:
            rows.append({"world": world[0], "score": n, "queries": t.height, "inv_top1": (t["r_inv"] == 1).mean(),
                         "top1": (t[f"r_{n}"] == 1).mean(), "top1_inv_miss": (miss[f"r_{n}"] == 1).mean(),
                         "mrr": (1 / t[f"r_{n}"]).mean(), "corr_inv": c[n].fill_nan(None).mean()})
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=60, float_precision=3):
        print(pl.DataFrame(rows).sort("world", "score"))


if __name__ == "__main__":
    main()
