"""Who beats the C2 truth under W1 on its serving list: provenance, catalogue, library, popularity, Tanimoto band.

    PYTHONPATH=src python scripts/c2rank/losers.py HEADROOM_DIR

Reads headroom.py's serving.parquet / headroom.parquet. Weighted by the judge's C2 importance weights
(`query_weights`, obscurity 1, np+pub) and unweighted per pool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_cache, tanimoto
from casmi.eval.report import prior_score, query_weights, truth_popularity

ROOT = Path("/home/marvin/Documents/repositories/casmi")


def packed(smiles: pl.Series) -> np.ndarray:
    """Packed Morgan r2/2048 of each SMILES from the cache (computed for misses)."""
    cache = morgan_cache()
    rows = cache.rows(smiles, workers=8)
    idx, _, off = cache.arrays()
    out = np.zeros((len(rows), 32), np.uint64)
    for i, r in enumerate(rows):
        b = idx[off[r]:off[r + 1]].astype(np.int64)
        np.bitwise_or.at(out[i], b >> 6, np.left_shift(np.uint64(1), (b & 63).astype(np.uint64)))
    return out


def main() -> None:
    d = Path(sys.argv[1])
    with usage.Scope() as scope:
        s = pl.read_parquet(d / "serving.parquet")
        h = pl.read_parquet(d / "headroom.parquet")
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        tp = truth_popularity(s)
        w = query_weights(q, tp, 1.0)
        c2 = h.filter(pl.col("cls") == "C2", pl.col("n_group").is_not_null()).select("qid", "pool", "rr_W1").join(w, on="qid", how="left")
        s = s.join(c2.select("qid"), on="qid", how="semi").with_columns(pop=prior_score(),
                                                                        npdb=pl.col("in_coconut") | pl.col("in_lotus"))
        t = s.filter("is_true").group_by("qid").agg(tv=pl.col("rank_score").max(), tsmi=pl.col("smiles").first(),
                                                    tpop=pl.col("pop").max(), tnp=pl.col("npdb").max())
        above = s.join(t, on="qid").filter(~pl.col("is_true"), pl.col("rank_score") > pl.col("tv"))
        # Tanimoto of every rival above the truth to the truth
        fa = packed(above["smiles"])
        ft = packed(above["tsmi"])
        inter = np.bitwise_count(fa & ft).sum(1)
        union = np.bitwise_count(fa).sum(1) + np.bitwise_count(ft).sum(1) - inter
        above = above.with_columns(tan=pl.Series(inter / np.maximum(union, 1)))
        above = above.with_columns(band=pl.col("tan").cut([0.3, 0.5, 0.7, 0.85], labels=["<.3", ".3-.5", ".5-.7", ".7-.85", ">=.85"]),
                                   more_pop=pl.col("pop") > pl.col("tpop"))
        above = above.join(c2.select("qid", "pool", "w"), on="qid")
        above.write_parquet(d / "above_c2.parquet")
        pl.Config.set_tbl_cols(30)
        pl.Config.set_tbl_width_chars(250)
        print("C2 queries:", c2.group_by("pool").agg(pl.len(), rr=pl.col("rr_W1").mean(), top1=(pl.col("rr_W1") == 1).mean()))
        wnp = c2.filter(pl.col("w").is_not_null())
        print("C2 np+pub judge-weighted W1 RR:", float((wnp["w"] * wnp["rr_W1"]).sum() / wnp["w"].sum()))
        print("rivals above the truth, per query (mean) and composition:")
        per = above.group_by("pool").agg(n=pl.len(), gen=pl.col("generated").mean(), npdb=pl.col("npdb").mean(),
                                         lib=pl.col("in_library").mean(), more_pop=pl.col("more_pop").mean(),
                                         tan_med=pl.col("tan").median())
        print(per.join(c2.group_by("pool").agg(nq=pl.len()), on="pool").with_columns(per_q=pl.col("n") / pl.col("nq")))
        print(above.group_by("pool", "band").agg(pl.len(), gen=pl.col("generated").mean(), npdb=pl.col("npdb").mean())
              .with_columns(share=pl.col("len") / pl.col("len").sum().over("pool")).sort("pool", "band"))
        # judge-weighted: share of the lost RR mass by the TOP rival's type (the one ranked first above truth)
        top = above.sort("rank_score", descending=True).group_by("qid").first()
        lost = c2.join(top.select("qid", "generated", "npdb", "in_library", "band", "more_pop"), on="qid", how="left").with_columns(
            loss=1 - pl.col("rr_W1"))
        for col in ("generated", "npdb", "band", "more_pop"):
            print(lost.filter(pl.col("loss") > 0).group_by("pool", col).agg(
                n=pl.len(), loss=pl.col("loss").sum(), wloss=(pl.col("loss") * pl.col("w")).sum()).with_columns(
                share=pl.col("loss") / pl.col("loss").sum().over("pool"),
                wshare=pl.col("wloss") / pl.col("wloss").sum().over("pool")).sort("pool", col))
        # RR by truth popularity bin and truth NP-membership
        tq = c2.join(t.select("qid", "tpop", "tnp"), on="qid")
        print(tq.with_columns(pbin=pl.col("tpop").cut([1.5, 4.5, 8.0])).group_by("pool", "pbin").agg(
            pl.len(), rr=pl.col("rr_W1").mean(), w=pl.col("w").sum()).sort("pool", "pbin"))
        print(tq.group_by("pool", "tnp").agg(pl.len(), rr=pl.col("rr_W1").mean()).sort("pool", "tnp"))
    print(scope.report())


if __name__ == "__main__":
    main()
