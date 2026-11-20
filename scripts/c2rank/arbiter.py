"""W1 vs c2 within the truth-formula group: the 2x2 of who is right, and a cross-fitted per-query arbiter.

    PYTHONPATH=src python scripts/c2rank/arbiter.py HEADROOM_DIR

Rows: W1's served list (`ranked_v3frag_g_s2`, plain W1, not the weight-2 writer fusion 58492694), every query with a
listed truth. Within the truth-formula group, "right" = the truth (metric representative: best truth row) is first
among the group. Orders compared (each the group taking W1's values in its order, `headroom.rr_reorder`): W1; c2's
canonical writer score alone; W1 + 2 c2 (z within group, the served .498 file's rule, reconstructed and checked
against `arms_rr.a_canon2`).

Arbiter: per query choose W1's or c2's group order from observables only (no truth): c2 margin (top-1 minus top-2)
and entropy over the group, W1 margin, whether their group top-1 agree, rank of c2's top-1 under W1 and of W1's
top-1 under c2, provenance / catalogue / library flags and popularity of both top-1s, group size, pool. Gradient
boosting on the target rr_c2 - rr_W1, cross-fitted in 5 folds grouped by truth formula; c2 chosen where the
held-out prediction is > 0. Reported against W1, c2, W1+2c2 and the truth-informed oracle max(rr_W1, rr_c2).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from headroom import rr_reorder  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.eval.report import prior_score, query_weights, truth_popularity  # noqa: E402

ROOT = Path("/home/marvin/Documents/repositories/casmi")
FEATURES = ["c2_margin", "c2_entropy", "w1_margin", "agree", "c2top_w1rank", "w1top_c2rank", "n_group",
            "w1top_gen", "c2top_gen", "w1top_lib", "c2top_lib", "w1top_np", "c2top_np", "w1top_pop", "c2top_pop",
            "w1_gap_outside", "pool_np", "pool_pub"]


def group_features(g: pl.DataFrame) -> pl.DataFrame:
    """Per query, from the truth-formula group's rows (no truth label used)."""
    g = g.with_columns(c2=pl.col("c2_canon").fill_null(pl.col("c2_canon").min().over("qid") - 1),
                       npdb=pl.col("in_coconut") | pl.col("in_lotus"), pop=prior_score())
    g = g.with_columns(w1r=pl.col("rank_score").rank("ordinal", descending=True).over("qid"),
                       c2r=pl.col("c2").rank("ordinal", descending=True).over("qid"))

    def top(by: str, p: str) -> list[pl.Expr]:
        t = pl.col(by) == 1
        return [pl.col("ik14").filter(t).first().alias(f"{p}_ik"), pl.col("generated").filter(t).first().cast(pl.Float64).alias(f"{p}top_gen"),
                pl.col("in_library").filter(t).first().cast(pl.Float64).alias(f"{p}top_lib"),
                pl.col("npdb").filter(t).first().cast(pl.Float64).alias(f"{p}top_np"), pl.col("pop").filter(t).first().alias(f"{p}top_pop")]

    def margin(c: str) -> pl.Expr:
        s = pl.col(c).sort(descending=True)
        return (s.first() - s.slice(1, 1).first()).fill_null(0)

    def entropy(c: str) -> pl.Expr:
        x = pl.col(c) - pl.col(c).max()
        p = x.exp() / x.exp().sum()
        return -(p * (p + 1e-300).log()).sum()

    f = g.group_by("qid").agg(
        *top("w1r", "w1"), *top("c2r", "c2"), n_group=pl.len().cast(pl.Float64),
        c2_margin=margin("c2"), c2_entropy=entropy("c2"), w1_margin=margin("rank_score"),
        c2top_w1rank=pl.col("w1r").filter(pl.col("c2r") == 1).first().cast(pl.Float64),
        w1top_c2rank=pl.col("c2r").filter(pl.col("w1r") == 1).first().cast(pl.Float64))
    return f.with_columns(agree=(pl.col("w1_ik") == pl.col("c2_ik")).cast(pl.Float64))


def main() -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    d = Path(sys.argv[1])
    with usage.Scope() as scope:
        s = pl.read_parquet(d / "serving.parquet")
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        s = s.with_columns(c2z=pl.col("c2_canon"))
        # W1 + 2 c2: z within (query, formula), unscored rows at the group mean (casmi.fusion.fused)
        zz = lambda c: ((pl.col(c) - pl.col(c).mean().over("qid", "formula")) / pl.col(c).std().over("qid", "formula").fill_null(0).replace(0, 1)).fill_null(0)  # noqa: E731
        s = s.with_columns(canon2=zz("rank_score") + 2 * zz("c2_canon"))
        res = q.select("qid", "pool", "cls", "formula")
        for name, col in (("W1", None), ("c2", "c2_canon"), ("canon2", "canon2")):
            r = rr_reorder(s, col).select("qid", pl.col("rr").alias(f"rr_{name}"))
            res = res.join(r, on="qid", how="inner")
        arms = pl.read_parquet(ROOT / "data/tmp/audit_20261119/ranker/arms_rr.parquet", columns=["qid", "a_W1", "a_canon2"])
        chk = res.join(arms, on="qid").select((pl.col("rr_W1") - pl.col("a_W1")).abs().max().alias("W1_vs_arms"),
                                              (pl.col("rr_canon2") - pl.col("a_canon2")).abs().mean().alias("canon2_vs_arms_mean"),
                                              ((pl.col("rr_canon2") - pl.col("a_canon2")).abs() > 1e-9).mean().alias("canon2_differs"))
        print("reconstruction check (rr over the whole list):", chk.to_dicts()[0])
        g = s.filter("group")
        oth = s.filter(~pl.col("group")).group_by("qid").agg(out_max=pl.col("rank_score").max())
        f = group_features(g).join(g.group_by("qid").agg(gmax=pl.col("rank_score").max()), on="qid").join(oth, on="qid", how="left")
        f = f.with_columns(w1_gap_outside=(pl.col("gmax") - pl.col("out_max")).fill_null(10.0))
        # group-level right/wrong (truth first within its group)
        t = g.filter("is_true").group_by("qid").agg(t_ik=pl.col("ik14"))
        f = f.join(t, on="qid").with_columns(w1_right=pl.col("t_ik").list.contains(pl.col("w1_ik")),
                                             c2_right=pl.col("t_ik").list.contains(pl.col("c2_ik")))
        res = res.join(f, on="qid").with_columns(pool_np=(pl.col("pool") == "np").cast(pl.Float64), pool_pub=(pl.col("pool") == "pub").cast(pl.Float64))
        w = query_weights(q, truth_popularity(s), 1.0)
        res = res.join(w, on="qid", how="left")
        c2q = res.filter(pl.col("cls") == "C2")
        pl.Config.set_tbl_rows(40)
        pl.Config.set_tbl_cols(20)
        pl.Config.set_tbl_width_chars(250)
        print("1. C2, truth first in its group: W1 right/wrong x c2 right/wrong (share of queries; mean RR per cell)")
        print(c2q.group_by("pool", "w1_right", "c2_right").agg(pl.len(), rr_W1=pl.col("rr_W1").mean(), rr_c2=pl.col("rr_c2").mean(),
                                                               rr_canon2=pl.col("rr_canon2").mean())
              .with_columns(share=pl.col("len") / pl.col("len").sum().over("pool"),
                            net_c2_minus_W1=(pl.col("rr_c2") - pl.col("rr_W1")) * pl.col("len") / pl.col("len").sum().over("pool"))
              .sort("pool", "w1_right", "c2_right"))
        # 2. arbiter, cross-fitted by truth formula, over every class (C2 reported first)
        x = res.select(FEATURES).to_numpy().astype(np.float64)
        y = (res["rr_c2"] - res["rr_W1"]).to_numpy()
        groups = res["formula"].to_numpy()
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(x, y, groups):
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)
            m.fit(x[tr], y[tr])
            pred[te] = m.predict(x[te])
        res = res.with_columns(pred=pl.Series(pred)).with_columns(
            rr_arb=pl.when(pl.col("pred") > 0).then("rr_c2").otherwise("rr_W1"), pick_c2=pl.col("pred") > 0,
            rr_orc=pl.max_horizontal("rr_W1", "rr_c2"))
        res.write_parquet(d / "arbiter.parquet")
        print("2. arbiter (held-out by formula) vs W1, c2, W1+2c2, oracle max(W1, c2):")
        print(res.group_by("pool", "cls").agg(pl.len(), *[pl.col(c).mean().round(4) for c in ("rr_W1", "rr_c2", "rr_canon2", "rr_arb", "rr_orc")],
                                              pick_c2=pl.col("pick_c2").mean().round(3)).sort("pool", "cls"))
        jw = res.filter(pl.col("cls") == "C2", pl.col("w").is_not_null())
        print("C2 np+pub judge-weighted:", {c: round(float((jw["w"] * jw[c]).sum() / jw["w"].sum()), 4) for c in ("rr_W1", "rr_c2", "rr_canon2", "rr_arb", "rr_orc")})
    print(scope.report())


if __name__ == "__main__":
    main()
