"""Where is MRR@25 lost? Per-query stage-1 / stage-2 truth ranks of A3 (fit 0) and the loss decomposition.

Buckets (each query's weighted loss w * (1 - RR) goes to exactly one): truth absent from the pool; in the pool but
outside the stage-1 top 500 (the shortlist; ordinal rank on the as-is stage-1 score, as casmi.rank.shortlist);
in the shortlist at stage-2 rank 1 (tie loss only), 2-5, 6-25, > 25. RR mixes 0.78 as-is / 0.22 NP-cleared (the
cleared copy is reranked over the same shortlist). Writes per-query table `queries.parquet` and `decomp.json`.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from scripts.weight_space.p2_ranker_common import (NON_NP_SHARE, OUT, POOL, STAGE1, STAGE2, BAG, lb_weights, queries,
                                                   rr_mid, truth_ranks)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = queries()
    s1 = pl.read_parquet(STAGE1, columns=["qid", "ik14", "is_true", "rank_score", "rank_score_non_np"])
    # Truth membership of the shortlist: ordinal stage-1 rank of each true row (as casmi.rank.shortlist).
    ordr = s1.select("qid", "is_true", o=pl.col("rank_score").rank("ordinal", descending=True).over("qid"))
    tr = ordr.filter(pl.col("is_true")).group_by("qid").agg(s1_ord=pl.col("o").min())
    per = q.join(tr, on="qid", how="left")
    r1 = truth_ranks(s1, "rank_score").select("qid", s1_better="better", s1_tied="tied")
    r1n = truth_ranks(s1, "rank_score_non_np").select("qid", s1n_better="better", s1n_tied="tied")
    ncand = s1.group_by("qid").agg(n_cands=pl.len())
    del s1, ordr
    s2 = pl.read_parquet(STAGE2, columns=["qid", "is_true", "rank_score", "rank_score_non_np"])
    r2 = truth_ranks(s2, "rank_score").select("qid", s2_better="better", s2_tied="tied")
    r2n = truth_ranks(s2, "rank_score_non_np").select("qid", s2n_better="better", s2n_tied="tied")
    del s2
    bag = pl.read_parquet(BAG, columns=["qid", "is_true", "rank_score", "rank_score_non_np"])
    rb = truth_ranks(bag, "rank_score").select("qid", b_better="better", b_tied="tied")
    rbn = truth_ranks(bag, "rank_score_non_np").select("qid", bn_better="better", bn_tied="tied")
    del bag
    for t in (r1, r1n, r2, r2n, rb, rbn, ncand):
        per = per.join(t, on="qid", how="left")
    # Truth provenance (first true row by stage-1 order is not needed: membership of any true row).
    prov = (pl.scan_parquet(POOL).filter(pl.col("is_true"))
            .select("qid", "in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided").collect()
            .group_by("qid").agg(pl.all().fill_null(False).any()))
    per = per.join(prov.rename({c: f"t_{c}" for c in prov.columns if c != "qid"}), on="qid", how="left")
    per = per.with_columns(in_pool=pl.col("s1_ord").is_not_null(),
                           in_short=(pl.col("s1_ord") <= 500).fill_null(False))

    def rr(b: str, t: str) -> np.ndarray:
        x = per.select(pl.col(b).fill_null(-1), pl.col(t).fill_null(0)).to_numpy().astype(float)
        out = rr_mid(x[:, 0], x[:, 1])
        return np.where(x[:, 0] < 0, 0.0, out)

    cols = {}
    for name, (a, b) in {"s1": ("s1_better", "s1_tied"), "s1n": ("s1n_better", "s1n_tied"),
                         "s2": ("s2_better", "s2_tied"), "s2n": ("s2n_better", "s2n_tied"),
                         "bag": ("b_better", "b_tied"), "bagn": ("bn_better", "bn_tied")}.items():
        cols[f"rr_{name}"] = rr(a, b)
    per = per.with_columns(**{k: pl.Series(v) for k, v in cols.items()})
    per = per.with_columns(rr=(1 - NON_NP_SHARE) * pl.col("rr_s2") + NON_NP_SHARE * pl.col("rr_s2n"),
                           rr_stage1=(1 - NON_NP_SHARE) * pl.col("rr_s1") + NON_NP_SHARE * pl.col("rr_s1n"),
                           rr_bag=(1 - NON_NP_SHARE) * pl.col("rr_bag") + NON_NP_SHARE * pl.col("rr_bagn"),
                           s2_rank=1 + pl.col("s2_better") + 0.5 * pl.col("s2_tied"),
                           s2n_rank=1 + pl.col("s2n_better") + 0.5 * pl.col("s2n_tied"),
                           s1_rank=1 + pl.col("s1_better") + 0.5 * pl.col("s1_tied"))
    per = per.with_columns(lbw=pl.Series(lb_weights(per)))
    per.write_parquet(OUT / "queries.parquet")

    wh = per["wh"].to_numpy()
    res = {"headline_fit0": float(wh @ per["rr"].to_numpy()), "headline_bag": float(wh @ per["rr_bag"].to_numpy()),
           "headline_stage1": float(wh @ per["rr_stage1"].to_numpy())}

    def buckets(df: pl.DataFrame, wcol: str, rank_col: str, rr_col: str) -> dict:
        w = df[wcol].to_numpy()
        tot = w.sum()
        if tot == 0:
            return {}
        rr_ = df[rr_col].to_numpy()
        loss = w * (1 - rr_)
        inp, ins = df["in_pool"].to_numpy(), df["in_short"].to_numpy()
        rk = df[rank_col].fill_null(1e9).to_numpy()
        b = {"absent": ~inp, "out_of_shortlist": inp & ~ins, "rank1": ins & (rk < 2),
             "rank2_5": ins & (rk >= 2) & (rk <= 5), "rank6_25": ins & (rk > 5) & (rk <= 25), "rank_gt25": ins & (rk > 25)}
        return {"mass": float(tot), "mrr": float((w * rr_).sum() / tot), "loss": float(loss.sum() / tot),
                "ceiling_perfect_s2": float((w * ins).sum() / tot), "ceiling_perfect_s1s2": float((w * inp).sum() / tot),
                "loss_by_bucket": {k: float(loss[m].sum() / tot) for k, m in b.items()},
                "mass_by_bucket": {k: float(w[m].sum() / tot) for k, m in b.items()}}

    # Bucket on the as-is rank (the cleared copy's rank enters only via the mixed RR).
    for wcol in ("wh", "lbw"):
        res[wcol] = {"all": buckets(per, wcol, "s2_rank", "rr")}
        for (pool, cls), g in per.group_by("pool", "cls", maintain_order=True):
            res[wcol][f"{pool}/{cls}"] = buckets(g, wcol, "s2_rank", "rr")
        for (cls,), g in per.group_by("cls", maintain_order=True):
            res[wcol][cls] = buckets(g, wcol, "s2_rank", "rr")
        for (nb,), g in per.group_by("nbin", maintain_order=True):
            res[wcol][f"nbin={nb}"] = buckets(g, wcol, "s2_rank", "rr")
    # e180 is zero-weight: report it unweighted per class.
    e = per.filter(pl.col("pool") == "e180").with_columns(uw=pl.lit(1.0))
    res["e180_unweighted"] = {c: buckets(g, "uw", "s2_rank", "rr") for (c,), g in e.group_by("cls", maintain_order=True)}
    # Stage-1 recall@K (as-is ordinal rank) under wh, and the stage-2 vs stage-1 transitions.
    o = per["s1_ord"].fill_null(10**9).to_numpy()
    res["stage1_recall_at"] = {str(k): {wc: float((per[wc].to_numpy() * (o <= k)).sum() / per[wc].sum())
                                        for wc in ("wh", "lbw")} for k in (1, 5, 25, 50, 100, 200, 300, 500, 1000, 2000)}
    s1r, s2r = per["s1_rank"].fill_null(1e9).to_numpy(), per["s2_rank"].fill_null(1e9).to_numpy()
    w = wh
    res["transitions_wh"] = {
        "s1_top1_s2_not": float((w * ((s1r < 2) & (s2r >= 2))).sum()), "s1_not_s2_top1": float((w * ((s1r >= 2) & (s2r < 2))).sum()),
        "s1_top25_s2_gt25": float((w * ((s1r <= 25) & (s2r > 25))).sum()), "s1_gt25_s2_top25": float((w * ((s1r > 25) & (s2r <= 25))).sum()),
        "mrr_s1_asis": float(w @ per["rr_s1"].to_numpy()), "mrr_s2_asis": float(w @ per["rr_s2"].to_numpy()),
        "mrr_s1_cleared": float(w @ per["rr_s1n"].to_numpy()), "mrr_s2_cleared": float(w @ per["rr_s2n"].to_numpy())}
    (OUT / "decomp.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("headline_fit0", "headline_bag", "headline_stage1")}, indent=1))
    print(json.dumps(res["wh"]["all"], indent=1))
    print(json.dumps(res["stage1_recall_at"], indent=1))


if __name__ == "__main__":
    main()
