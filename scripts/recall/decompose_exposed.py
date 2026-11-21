"""Where the exposed v3_frag inverse loses truths on the served eval pool (CPU, existing scores only).

Per query with an in-pool truth: the truth's best copy rank under the two-tower dot (inv_mean, A0) and the cross
head (xe_mean, A1) among distinct rival identities (ik14, best copy), and who outranks it: same formula or another,
generated or catalogue rows. Also the rank within the truth's formula alone, which separates formula confusion
from isomer confusion. Strata: pool source, class, truth familiarity (train_nn).

Exposed regime: v3_frag trained on all non-eval spectra; eval C2/C3 query spectra withheld. Selection-biased pool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope

ROOT = Path("/home/marvin/Documents/repositories/casmi")
POOL = ROOT / "data/eval_v2g/pool.parquet"
SCORES = ROOT / "data/eval_v2g/scores/inv_v3_frag.parquet"
NOVELTY = ROOT / "data/aligned/novelty.parquet"
QUERIES = ROOT / "data/splits/queries.parquet"
KS = (25, 100, 500, 1000, 2000, 3000, 5000, 10000)


CHUNK = 128  # queries per read: both files are sorted by qid, so a range reads only its row groups


def load(lo: int, hi: int) -> pl.DataFrame:
    """Pool rows of queries lo..hi-1 with their scores (row-aligned files), string keys hashed."""
    keep = pl.col("qid").is_between(lo, hi - 1)
    p = (pl.scan_parquet(POOL).filter(keep).select("qid", pl.col("ik14").hash().alias("ik"),
                                                  pl.col("formula").hash().alias("fh"), "is_true", "generated", "guided")
         .collect())
    s = pl.scan_parquet(SCORES).filter(keep).select("qid", "inv_mean", "xe_mean").collect()
    assert p.height == s.height and (p["qid"] == s["qid"]).all()
    return p.with_columns(s["inv_mean"], s["xe_mean"])


def per_query(df: pl.DataFrame) -> pl.DataFrame:
    """Per query with an in-pool truth: rival counts and outrankers by formula and origin, for each score."""
    # One row per (query, identity): best copy per score, truth flag, generated only if every copy is generated.
    ident = df.group_by("qid", "ik").agg(
        pl.col("is_true").any(), pl.col("fh").first(), pl.col("generated").all().alias("gen_only"),
        pl.col("guided").any().alias("guided_any"), pl.col("inv_mean").max(), pl.col("xe_mean").max())
    # A truth can carry several identities (ik14 spellings of one metric key): its best copy per score.
    truth = ident.filter("is_true").group_by("qid").agg(
        pl.col("fh").first().alias("tfh"), pl.col("gen_only").all().alias("t_gen"),
        (pl.col("gen_only") & pl.col("guided_any")).any().alias("t_guided"),
        pl.col("inv_mean").max().alias("t_inv"), pl.col("xe_mean").max().alias("t_xe"), pl.len().alias("t_idents"))
    riv = ident.filter(~pl.col("is_true")).join(truth, on="qid", how="inner").with_columns(
        plain=pl.col("gen_only") & ~pl.col("guided_any"), guided=pl.col("gen_only") & pl.col("guided_any"))
    n_pool = ident.group_by("qid").len("n_ident")
    agg = []
    for s in ("inv", "xe"):
        above = pl.col(f"{s}_mean") > pl.col(f"t_{s}")
        same = pl.col("fh") == pl.col("tfh")
        agg += [
            above.sum().alias(f"{s}_above"),
            (above & same).sum().alias(f"{s}_above_sf"),
            (above & ~same).sum().alias(f"{s}_above_of"),
            (above & same & pl.col("gen_only")).sum().alias(f"{s}_above_sf_gen"),
            (above & ~same & pl.col("gen_only")).sum().alias(f"{s}_above_of_gen"),
            (above & pl.col("plain")).sum().alias(f"{s}_above_plain"),
            (above & pl.col("guided")).sum().alias(f"{s}_above_guided"),
            (pl.col(f"{s}_mean") == pl.col(f"t_{s}")).sum().alias(f"{s}_ties"),
        ]
    q = riv.group_by("qid").agg(*agg, same_n=(pl.col("fh") == pl.col("tfh")).sum(), gen_n=pl.col("gen_only").sum(),
                                plain_n=pl.col("plain").sum(), guided_n=pl.col("guided").sum())
    return q.join(truth.select("qid", "t_gen", "t_guided"), on="qid").join(n_pool, on="qid").with_columns(
        origin=pl.when(~pl.col("t_gen")).then(pl.lit("catalogue")).when(pl.col("t_guided")).then(pl.lit("guided"))
        .otherwise(pl.lit("plain")))


def main(out: Path) -> None:
    with Scope() as scope:
        n_q = pl.scan_parquet(POOL).select(pl.col("qid").max()).collect().item() + 1
        q = pl.concat([per_query(load(lo, min(lo + CHUNK, n_q))) for lo in range(0, n_q, CHUNK)])
        # The served pool's qid is the row of data/splits/queries.parquet (truth formulas agree on all 2,236).
        nov = pl.read_parquet(QUERIES, columns=["mol_id", "pool", "cls"]).with_row_index("qid").with_columns(
            pl.col("qid").cast(pl.UInt32))
        nn = pl.read_parquet(NOVELTY).filter(pl.col("set") == "eval").select("mol_id", "train_nn")
        nov = nov.join(nn, on="mol_id", how="left").drop("mol_id")
        q = q.join(nov, on="qid", how="left").with_columns(
            band=pl.when(pl.col("train_nn").is_null()).then(pl.lit("none")).when(pl.col("train_nn") < 0.4).then(pl.lit("<.4")).when(pl.col("train_nn") < 0.6).then(pl.lit(".4-.6"))
            .when(pl.col("train_nn") < 0.8).then(pl.lit(".6-.8")).otherwise(pl.lit(">=.8")))
        q.write_parquet(out / "exposed_per_query.parquet")

        def summ(g: pl.DataFrame) -> dict:
            r = {"n": g.height, "median_pool": float(g["n_ident"].median()), "median_sf": float(g["same_n"].median())}
            for s in ("inv", "xe"):
                rank = g[f"{s}_above"].to_numpy() + 1
                rank_sf = g[f"{s}_above_sf"].to_numpy() + 1
                r[s] = {f"@{k}": round(float((rank <= k).mean()), 4) for k in KS}
                r[s]["sf_only@1000"] = round(float((rank_sf <= 1000).mean()), 4)
                r[s]["sf_only@100"] = round(float((rank_sf <= 100).mean()), 4)
                r[s]["@1000_ties_against"] = round(float((rank + g[f"{s}_ties"].to_numpy() <= 1000).mean()), 4)
                lost = g.filter(pl.col(f"{s}_above") >= 1000)
                if lost.height:
                    tot = lost[f"{s}_above"].sum()
                    riv_n = lost["n_ident"] - 1
                    enrich = {}
                    for kind, num, den in (("generated", pl.col(f"{s}_above_sf_gen") + pl.col(f"{s}_above_of_gen"), "gen_n"),
                                           ("plain", pl.col(f"{s}_above_plain"), "plain_n"),
                                           ("guided", pl.col(f"{s}_above_guided"), "guided_n"),
                                           ("same_formula", pl.col(f"{s}_above_sf"), "same_n")):
                        out_share = lost.select(num / pl.col(f"{s}_above")).to_series()
                        riv_share = lost[den] / riv_n
                        enrich[kind] = {"pooled_outranker_share": round(float(lost.select(num.sum()).item() / tot), 3),
                                        "pooled_rival_share": round(float(lost[den].sum() / riv_n.sum()), 3),
                                        "median_query_ratio": round(float((out_share / riv_share).median()), 3)}
                    rank_lost = lost[f"{s}_above"].to_numpy() + 1
                    r[s]["lost@1000_detail"] = {"enrichment": enrich,
                                                "rank_quartiles": [int(x) for x in np.percentile(rank_lost, [25, 50, 75])],
                                                "rank_pct_of_pool_median": round(float(np.median(rank_lost / lost["n_ident"].to_numpy())), 3),
                                                "top10_query_share_of_outrankers": round(float(np.sort(lost[f"{s}_above"].to_numpy())[::-1][:10].sum() / tot), 3)}
                    r[s]["lost@1000"] = {
                        "n": lost.height,
                        "share_outrankers_other_formula": round(lost[f"{s}_above_of"].sum() / tot, 3),
                        "share_outrankers_generated": round((lost[f"{s}_above_sf_gen"].sum() + lost[f"{s}_above_of_gen"].sum()) / tot, 3),
                        "lost_even_within_formula": int((lost[f"{s}_above_sf"] >= 1000).sum()),
                    }
            return r

        res = {"all": summ(q)}
        q = q.with_columns(origin_pool=pl.col("origin") + "/" + pl.col("pool").cast(pl.String))
        for col in ("pool", "cls", "band", "origin", "origin_pool"):
            res[col] = {str(k[0]): summ(g) for k, g in q.group_by(col, maintain_order=False)}
    res["usage"] = scope.report()
    (out / "exposed_decompose.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res["all"], indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
