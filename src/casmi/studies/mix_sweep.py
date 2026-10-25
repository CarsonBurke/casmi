"""Paired pipeline comparisons over a broad range of hidden-test compositions.

The headline (`casmi.eval.report`) fixes three public-board-derived assumptions: the class mix `CLASS_MIX`
(16/45/39), the share `NON_NP_SHARE` (0.22) of C1/C2 truths outside COCONUT/LOTUS, and the obscurity
`OBSCURITY` of the importance weights. A choice between pipelines should not hinge on them. Per arm and query
this computes the reciprocal rank in both truth worlds (NP annotations kept or cleared), then each class's
weighted MRR under the report's query weights (normalised within the class), and recombines them over a grid:
C1 in 0.05-0.35, C3 in 0.10-0.60 (C2 the rest), non-NP share 0-0.45, obscurity 0 / 0.5 / 1. Differences to the
first arm carry 90 % intervals from a query bootstrap within (pool, class) cells, paired across arms. Reciprocal
ranks are midrank (`casmi.eval.report`'s default, the recorded definition; `--out`'s headlines too).

    uv run python -m casmi.studies.mix_sweep --arm W1=data/eval_v2g/pool.parquet:data/eval_v2g/ranked_v3frag_g_s2.parquet \
        --arm unguided=data/eval_v2/pool.parquet:data/eval_v2/ranked_v3_frag_s2_readout2_bag8.parquet
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.report import HEADLINE_POOLS, query_weights, reciprocal_ranks, truth_popularity
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
CLASSES = ("C1", "C2", "C3")
C1_GRID = (0.05, 0.10, 0.16, 0.25, 0.35)
C3_GRID = (0.10, 0.25, 0.39, 0.50, 0.60)
NON_NP_GRID = (0.0, 0.22, 0.45)
OBSCURITY_GRID = (0.0, 0.5, 1.0)


def arm_rr(pool: Path, ranked: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(qid, rr, rr_non) for queries with the truth among the candidates; and the truth popularity table."""
    cands = (pl.read_parquet(pool, columns=["qid", "ik14", "pc_literature", "pc_patents", "pc_synonyms"])
             .join(pl.read_parquet(ranked), on=["qid", "ik14"]))
    keep = cands.drop("rank_score_non_np")
    rr = reciprocal_ranks(keep, "rank_score")
    rr_non = reciprocal_ranks(cands.drop("rank_score").rename({"rank_score_non_np": "rank_score"}), "rank_score")
    return rr.join(rr_non.rename({"rr": "rr_non"}), on="qid", how="full", coalesce=True), truth_popularity(cands)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=POOL:RANKED; the first arm is the reference")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    queries = read_queries(args.queries).filter(pl.col("pool").is_in(list(HEADLINE_POOLS)))
    names, rrs, pop = [], [], None
    for spec in args.arm:
        name, paths = spec.split("=", 1)
        pool, ranked = paths.split(":")
        rr, p = arm_rr(Path(pool), Path(ranked))
        names.append(name)
        rrs.append(rr.rename({"rr": f"rr_{name}", "rr_non": f"non_{name}"}))
        pop = p if pop is None else pop  # the truths' popularity does not depend on the arm
    q = queries.select("qid", "pool", "cls")
    for rr in rrs:
        q = q.join(rr, on="qid", how="left")
    q = q.with_columns(pl.exclude("qid", "pool", "cls").fill_null(0.0)).sort("qid")

    # Per obscurity: within-class weights (each class sums to 1) and per-cell index arrays for the bootstrap.
    rng = np.random.default_rng(0)
    cells = q.with_row_index("i").group_by("pool", "cls", maintain_order=True).agg("i")
    boot_idx = [(c, rng.integers(0, len(ix), (args.boot, len(ix))), np.asarray(ix))
                for c, ix in zip(cells["cls"], cells["i"], strict=True)]
    rr = {n: q[f"rr_{n}"].to_numpy() for n in names}
    non = {n: q[f"non_{n}"].to_numpy() for n in names}
    rows = []
    for a in OBSCURITY_GRID:
        w = q.select("qid", "cls").join(query_weights(queries, pop, a), on="qid", how="left")
        wv = w.with_columns(pl.col("w") / pl.col("w").sum().over("cls"))["w"].fill_null(0.0).to_numpy()
        # class means per arm and world: point (arm, world, class) and bootstrap (boot, arm, world, class)
        point = np.zeros((len(names), 2, 3))
        boot = np.zeros((args.boot, len(names), 2, 3))
        for c, idx, ix in boot_idx:
            k = CLASSES.index(c)
            wc = wv[ix]
            ws = wc[idx]
            scale = wc.sum() / ws.sum(1)  # the cell keeps its total weight within the class
            for j, n in enumerate(names):
                for world, src in enumerate((rr[n], non[n])):
                    v = src[ix]
                    point[j, world, k] += wc @ v
                    boot[:, j, world, k] += scale * np.einsum("bq,bq->b", ws, v[idx])
        for c1, c3, f in itertools.product(C1_GRID, C3_GRID, NON_NP_GRID):
            c2 = 1 - c1 - c3
            if c2 < 0.05:
                continue
            mix = np.array([c1, c2, c3])
            def head(x, f=f, mix=mix):  # (..., 2, 3) -> (...)
                return ((1 - f) * x[..., 0, :] + f * x[..., 1, :]) @ mix
            hp, hb = head(point), head(boot)
            for j, n in enumerate(names):
                d = hb[:, j] - hb[:, 0]
                rows.append({"obscurity": a, "c1": c1, "c2": round(c2, 2), "c3": c3, "non_np": f, "arm": n,
                             "headline": hp[j], "diff": hp[j] - hp[0], "diff_lo": np.quantile(d, 0.05),
                             "diff_hi": np.quantile(d, 0.95), "p_better": (d > 0).mean()})
    out = pl.DataFrame(rows)
    if args.out is not None:
        out.write_parquet(args.out)
    others = out.filter(pl.col("arm") != names[0])
    with pl.Config(tbl_rows=200, tbl_width_chars=220, float_precision=4):
        print("per-class weighted MRR (midrank tie RR) at obscurity 1 (kept / cleared NP annotations):")
        w = q.select("qid", "cls").join(query_weights(queries, pop, 1.0), on="qid", how="left").with_columns(
            pl.col("w") / pl.col("w").sum().over("cls"))
        print(q.join(w.drop("cls"), on="qid").group_by("cls").agg(
            *[(pl.col("w") * pl.col(f"rr_{n}")).sum().alias(f"{n}") for n in names],
            *[(pl.col("w") * pl.col(f"non_{n}")).sum().alias(f"{n}_non") for n in names]).sort("cls"))
        print("\nheadline difference (midrank tie RR) to the reference over the grid (all compositions):")
        print(others.group_by("arm", "obscurity").agg(
            pl.col("diff").min().alias("diff_min"), pl.col("diff").median().alias("diff_med"), pl.col("diff").max().alias("diff_max"),
            (pl.col("diff_lo") > 0).mean().alias("share_sig_better"), (pl.col("diff_hi") < 0).mean().alias("share_sig_worse"))
            .sort("arm", "obscurity"))
        print("\nat obscurity 1, non-NP share 0.22 (midrank tie RR):")
        print(others.filter((pl.col("obscurity") == 1.0) & (pl.col("non_np") == 0.22))
              .select("arm", "c1", "c2", "c3", "headline", "diff", "diff_lo", "diff_hi", "p_better").sort("arm", "c1", "c3"))


if __name__ == "__main__":
    main()
