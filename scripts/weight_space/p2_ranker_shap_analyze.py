"""Analyse the stage-2 TreeSHAP sample (p2_ranker_shap): what decides truth vs its top competitor.

Within a query every row is scored by the same booster, so phi(competitor) - phi(truth) summed over features is
exactly the score margin; grouping features into families splits that margin. Competitor = the best-scored non-true
row (as-is). Failures: truth in the shortlist and beaten (as-is). The NP-cleared case uses the cleared truth row
against the same (unchanged) rivals. Output OUT/shap/analysis.json and figures.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from scripts.weight_space.p2_ranker_common import OUT, family

SHORTCUT = ("db_flags", "generation", "formula_comp", "query_const")


def main() -> None:
    d = OUT / "shap"
    s = pl.read_parquet(d / "sample.parquet")
    q = pl.read_parquet(OUT / "queries.parquet").select("qid", "pool", "cls", "wh", "lbw", "nbin")
    imp = pl.read_parquet(d / "importance.parquet")
    inter = pl.read_parquet(d / "interactions.parquet")
    phic = [c for c in s.columns if c.startswith("phi.") and c != "phi.bias"]
    feats = [c[4:] for c in phic]
    fams = sorted({family(f) for f in feats})
    fam_of = np.array([family(f) for f in feats])
    P = s.select(phic).to_numpy().astype(np.float64)
    F = np.stack([P[:, fam_of == f].sum(1) for f in fams], 1)
    res = {"families": fams}
    res["gain_by_family"] = {st: {r[0]: {"gain": r[1], "split": r[2]} for r in imp.filter(pl.col("stage") == st)
                                  .group_by("family").agg(pl.col("gain").sum(), pl.col("split").sum())
                                  .sort("gain", descending=True).iter_rows()} for st in ("s1", "s2")}
    res["top_features_s2"] = imp.filter(pl.col("stage") == "s2").sort("gain", descending=True).head(25).select("feature", "gain", "split").rows()
    res["top_features_s1"] = imp.filter(pl.col("stage") == "s1").sort("gain", descending=True).head(25).select("feature", "gain", "split").rows()
    fi = inter.group_by("stage", pl.min_horizontal("fa", "fb").alias("f1"), pl.max_horizontal("fa", "fb").alias("f2")).agg(pl.col("gain").sum())
    res["interactions_s2_top_features"] = inter.filter(pl.col("stage") == "s2").head(20).select("a", "b", "gain").rows()
    res["interactions_s2_families"] = fi.filter(pl.col("stage") == "s2").sort("gain", descending=True).head(15).select("f1", "f2", "gain").rows()

    # Within-query spread of each family's contribution (as-is rows only), averaged over queries (wh-weighted).
    asis = (s["kind"] != "truth_cleared").to_numpy()
    sq = s["qid"].to_numpy()
    dfF = pl.DataFrame(F[asis], schema=fams).with_columns(qid=pl.Series(sq[asis]))
    sd = dfF.group_by("qid").agg([pl.col(f).std() for f in fams]).join(q, on="qid")
    w = sd["wh"].to_numpy()
    res["within_query_sd_by_family_wh"] = {f: float(w @ sd[f].fill_null(0).to_numpy() / w.sum()) for f in fams}
    e = sd.filter(pl.col("pool") == "e180")
    res["within_query_sd_by_family_e180"] = {f: float(e[f].fill_null(0).mean()) for f in fams}

    # Truth vs top competitor.
    meta = s.select("qid", "kind", "score", "is_true").with_row_index("i")
    tr = meta.filter(pl.col("kind") == "truth").sort("score", descending=True).group_by("qid").first()
    trc = meta.filter(pl.col("kind") == "truth_cleared").sort("score", descending=True).group_by("qid").first()
    comp = meta.filter(~pl.col("is_true")).sort("score", descending=True).group_by("qid").head(2)
    c1 = comp.group_by("qid").first()
    c2 = comp.group_by("qid").agg(pl.col("i").last().alias("i2"), pl.col("score").last().alias("score2"))
    pairs = (tr.select("qid", it="i", st="score").join(c1.select("qid", ic="i", sc="score"), on="qid")
             .join(c2, on="qid").join(trc.select("qid", itc="i", stc="score"), on="qid", how="left").join(q, on="qid"))
    it, ic, i2 = pairs["it"].to_numpy(), pairs["ic"].to_numpy(), pairs["i2"].to_numpy()
    fail = (pairs["sc"] > pairs["st"]).to_numpy()
    D = F[ic] - F[it]                      # > 0: the family favours the competitor
    M = F[it] - np.where(fail[:, None], F[ic], F[i2])  # successes: margin over the runner-up
    pairs = pairs.with_columns(fail=pl.Series(fail))
    pairs.select("qid", "pool", "cls", "wh", "fail", "st", "sc").write_parquet(d / "pairs.parquet")
    np.save(d / "pair_delta.npy", D)

    def summarise(mask: np.ndarray, wt: np.ndarray, X: np.ndarray) -> dict:
        ww = wt[mask]
        if ww.sum() == 0:
            ww = np.ones(mask.sum())
        Xm = X[mask]
        tot = Xm.sum(1)
        pos = np.clip(Xm, 0, None)
        dec = np.argmax(Xm, 1)
        short = np.isin(np.array(fams), SHORTCUT)
        x_short = Xm[:, short].sum(1)
        return {"n": int(mask.sum()), "mass": float(wt[mask].sum()),
                "mean_margin": float(ww @ tot / ww.sum()),
                "mean_delta_by_family": {f: float(ww @ Xm[:, j] / ww.sum()) for j, f in enumerate(fams)},
                "share_of_abs_delta": {f: float(ww @ np.abs(Xm[:, j]) / (ww @ np.abs(Xm).sum(1))) for j, f in enumerate(fams)},
                "share_of_pos_delta": {f: float(ww @ pos[:, j] / (ww @ pos.sum(1))) for j, f in enumerate(fams)},
                "decisive_family_share": {f: float(ww @ (dec == j) / ww.sum()) for j, f in enumerate(fams)},
                # The margin would change sign if the family's contribution difference were removed.
                "flip_if_family_removed": {f: float(ww @ ((tot - Xm[:, j]) * tot < 0) / ww.sum()) for j, f in enumerate(fams)},
                "shortcut_share_abs": float(ww @ np.abs(x_short) / (ww @ np.abs(Xm).sum(1))),
                "flip_if_shortcut_removed": float(ww @ ((tot - x_short) * tot < 0) / ww.sum()),
                "shortcut_favours_comp": float(ww @ (x_short > 0) / ww.sum())}

    wh = pairs["wh"].to_numpy()
    cls, pool = pairs["cls"].to_numpy(), pairs["pool"].to_numpy()
    hp = pool != "e180"
    res["fail_asis"] = {"all": summarise(fail & hp, wh, D)}
    res["success_margin"] = {"all": summarise(~fail & hp, wh, M)}
    for c in ("C1", "C2", "C3"):
        res["fail_asis"][c] = summarise(fail & hp & (cls == c), wh, D)
        res["success_margin"][c] = summarise(~fail & hp & (cls == c), wh, M)
    for c in ("C2", "C3"):
        res["fail_asis"][f"e180/{c}"] = summarise(fail & (pool == "e180") & (cls == c), np.ones(len(wh)), D)
    # Cleared truths vs the same top rival.
    hc = pairs["itc"].is_not_null().to_numpy()
    itc = pairs["itc"].fill_null(0).to_numpy()
    Dc = F[ic] - F[itc]
    failc = hc & (pairs["sc"].to_numpy() > pairs["stc"].fill_null(np.inf).to_numpy())
    res["fail_cleared"] = summarise(failc & hp, wh, Dc)
    res["cleared_vs_asis_truth_delta"] = {f: float(wh[hc & hp] @ (F[itc] - F[it])[hc & hp, j] / wh[hc & hp].sum()) for j, f in enumerate(fams)}
    # Per-feature top contributors to failure margins (wh-weighted mean delta).
    Dfe = P[ic] - P[it]
    m = fail & hp
    top = np.argsort(-(wh[m] @ Dfe[m]))[:20]
    res["top_features_favouring_competitor"] = [(feats[j], float(wh[m] @ Dfe[m, j] / wh[m].sum())) for j in top]
    bot = np.argsort(wh[m] @ Dfe[m])[:15]
    res["top_features_favouring_truth_in_failures"] = [(feats[j], float(wh[m] @ Dfe[m, j] / wh[m].sum())) for j in bot]
    (d / "analysis.json").write_text(json.dumps(res, indent=1))
    for k in ("gain_by_family", "fail_asis", "fail_cleared", "success_margin"):
        print(k, json.dumps(res[k], indent=0)[:6000])
    print(json.dumps(res["top_features_favouring_competitor"]), json.dumps(res["top_features_favouring_truth_in_failures"]))
    print(json.dumps(res["interactions_s2_families"]), json.dumps(res["interactions_s2_top_features"]))
    print(json.dumps(res["within_query_sd_by_family_wh"]), json.dumps(res["cleared_vs_asis_truth_delta"]))


if __name__ == "__main__":
    main()
