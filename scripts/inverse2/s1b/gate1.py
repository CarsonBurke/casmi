"""S1-B's gate 1 (registered in the s1-b-bag-model pre-registration): db spectrum information on omnirow's np500
pools, read with casmi.eval.spectrum_info as omnirow read f844f216's 1.30. That read keeps the rows with pool "db"
plus the truths, left-joins each read's joint_mean, and takes spectrum_information(right, permuted).
Arms come from data/tmp/inverse2_20261121/s1b/np500/<arm>/inverse{,_perm}.parquet (np500.sh); f844 is omnirow's own.
Paired reads use compare() (median with a 95% bootstrap, mean +- se, share positive, n) for each bag arm against
ctrl, f844 and dens, and for S1-P against f844. A single-scan placebo (np500 queries with one spectrum) is read beside it.
Gate 1's primary (the lead's amendment, registered before any arm was read): the fusion gain over omni kin2 +
NP_Score. Per arm, the fixed, unfitted per-query z-sum z(kin2) + z(NP_Score) + z(arm joint_mean) is read as softmax
nats (soft_information; T fitted on the other half of a stratified 2-fold split) and rank 1; the arm passes if its
fused softmax nats minus ctrl's fused softmax nats, paired per query, has its 95% interval above 0. Secondary: the
contrast read (each candidate ranked by its right score minus its permuted score, which cancels a spectrum-invariant
term) of xe_mean and joint_mean, as rank nats, paired against ctrl. Raw spectrum information is reported.
usage: gate1.py OUT_JSON [ARM ...]   (run with the main checkout's src on PYTHONPATH)"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.spectrum_info import (compare, soft_information, spectrum_information, stratified_folds, summarise,
                                      truth_ranks)

R = Path("/home/marvin/Documents/repositories/casmi/data/tmp")
NP500 = R / "verifier_20261122/np500"
ARMS = R / "inverse2_20261121/s1b/np500"


def info(d: Path, rows: pl.DataFrame) -> pl.DataFrame:
    reads = []
    for v in ("", "_perm"):
        s = pl.read_parquet(d / f"inverse{v}.parquet", columns=["qid", "ik14", "joint_mean"]).with_columns(
            pl.col("qid").cast(pl.UInt32)).rename({"joint_mean": "score"})
        reads.append(rows.join(s, on=["qid", "ik14"], how="left", maintain_order="left"))
    return spectrum_information(*reads, "score")


def scores(d: Path, rows: pl.DataFrame, perm: bool) -> pl.DataFrame:
    f = d / f"inverse{'_perm' if perm else ''}.parquet"
    s = pl.read_parquet(f, columns=["qid", "ik14", "xe_mean", "joint_mean"])
    return rows.join(s.with_columns(pl.col("qid").cast(pl.UInt32)), on=["qid", "ik14"], how="left", maintain_order="left")


def z(e: pl.Expr) -> pl.Expr:
    return ((e - e.mean().over("qid")) / e.std().over("qid")).fill_nan(0).fill_null(0)


def fusion(d: Path, base: pl.DataFrame, folds: dict, col: str = "joint_mean") -> pl.DataFrame:
    """Per query: the fused read's softmax nats and rank 1 (z(kin2) + z(NP_Score) + z(col)), and the contrast reads'
    rank nats (xe, joint). S1-C's primary fuses xe_mean (its registration); S1-B's fuses joint_mean."""
    t = scores(d, base, False)
    p = scores(d, base, True).select(xe_p="xe_mean", joint_p="joint_mean")
    t = t.hstack(p).with_columns(fused=z(pl.col("kin2")) + z(pl.col("nps")) + z(pl.col(col)),
                                 xe_contrast=pl.col("xe_mean") - pl.col("xe_p"),
                                 joint_contrast=pl.col("joint_mean") - pl.col("joint_p"))
    out = truth_ranks(t, "fused").select("qid", fused_rank1="rank1").join(
        soft_information(t, "fused", folds).select("qid", fused_soft="soft"), on="qid")
    for c in ("xe_contrast", "joint_contrast"):
        out = out.join(truth_ranks(t, c).select("qid", pl.col("info").alias(c)), on="qid")
    return out


if __name__ == "__main__":
    out, arms = Path(sys.argv[1]), sys.argv[2:] or ["s1-p", "s1-c", "ctrl", "dens", "cond", "peaks"]
    rows = (pl.read_parquet(NP500 / "rows.parquet", columns=["qid", "ik14", "pool", "is_true"])
            .with_columns(pl.col("qid").cast(pl.UInt32)).filter((pl.col("pool") == "db") | pl.col("is_true")))
    n_spec = pl.read_parquet(NP500 / "queries.parquet").select(
        pl.col("qid").cast(pl.UInt32), n_spectra=pl.col("spectra").list.len())
    got = {"f844": info(NP500, rows)}
    for a in arms:
        if (ARMS / a / "inverse_perm.parquet").exists():
            got[a] = info(ARMS / a, rows)
    report = {"arms": {a: summarise(i["spectrum"].to_numpy()) | {"right": summarise(i["right"].to_numpy()),
                                                                 "permuted": summarise(i["permuted"].to_numpy())}
                       for a, i in got.items()}}
    pairs = [("s1-p", "f844"), ("ctrl", "f844"), ("dens", "ctrl")] + [
        (b, r) for b in ("cond", "peaks") for r in ("ctrl", "dens", "f844")]
    report["paired"] = {f"{a}-{b}": compare(got[a], got[b]) for a, b in pairs if a in got and b in got}
    single = n_spec.filter(pl.col("n_spectra") == 1)["qid"].implode()
    report["single_scan_placebo"] = {
        f"{a}-dens": compare(got[a].filter(pl.col("qid").is_in(single)), got["dens"].filter(pl.col("qid").is_in(single)))
        for a in ("cond", "peaks") if a in got and "dens" in got}
    # by the query's scan count: a bag effect belongs to multi-scan queries (1; 2-4, within training's bags; >4, split)
    band = {"1": pl.col("n_spectra") == 1, "2-4": pl.col("n_spectra").is_between(2, 4), ">4": pl.col("n_spectra") > 4}
    report["by_scans"] = {f"{a}-{b}@{k}": compare(*(got[x].filter(pl.col("qid").is_in(n_spec.filter(e)["qid"].implode()))
                                                     for x in (a, b)))
                          for a, b in pairs if a in got and b in got for k, e in band.items()}
    # the primary: the fusion gain over kin2 + NP_Score, paired against ctrl (and the base, for scale)
    key = lambda f: f.with_columns(pl.col("qid").cast(pl.UInt32))  # noqa: E731
    base = (rows.drop("pool")
            .join(key(pl.read_parquet(NP500 / "table/scores/kin2.parquet", columns=["qid", "ik14", "score"]))
                  .rename({"score": "kin2"}), on=["qid", "ik14"], how="left", maintain_order="left")
            .join(key(pl.read_parquet(NP500 / "prior_np.parquet", columns=["qid", "ik14", "np_score"]))
                  .rename({"np_score": "nps"}), on=["qid", "ik14"], how="left", maintain_order="left"))
    folds = stratified_folds(pl.read_parquet(NP500 / "query_list.parquet").select(pl.col("qid").cast(pl.UInt32), "stratum"))
    b = base.with_columns(fused=z(pl.col("kin2")) + z(pl.col("nps")))
    fb = truth_ranks(b, "fused").select("qid", fused_rank1="rank1").join(
        soft_information(b, "fused", folds).select("qid", fused_soft="soft"), on="qid")
    fu = {"f844": fusion(NP500, base, folds)} | {a: fusion(ARMS / a, base, folds) for a in got if a != "f844"}
    report["primary_fusion"] = {
        "base_kin2_nps": {"soft": summarise(fb["fused_soft"]), "rank1": float(fb["fused_rank1"].mean())},
        "arms": {a: {"soft": summarise(f["fused_soft"]), "rank1": float(f["fused_rank1"].mean()),
                     "gain_over_base": compare(f, fb, "fused_soft")} for a, f in fu.items()},
        "paired": {f"{a}-{r}": compare(fu[a], fu[r], "fused_soft") | {
            "rank1": float(fu[a]["fused_rank1"].mean() - fu[r]["fused_rank1"].mean())}
            for a, r in [("dens", "ctrl"), ("cond", "ctrl"), ("peaks", "ctrl"), ("cond", "dens"), ("peaks", "dens"),
                         ("s1-p", "f844"), ("ctrl", "f844")] if a in fu and r in fu}}
    report["secondary_contrast"] = {
        f"{a}-{r}:{c}": compare(fu[a], fu[r], c) for c in ("xe_contrast", "joint_contrast")
        for a, r in [("dens", "ctrl"), ("cond", "ctrl"), ("peaks", "ctrl"), ("s1-p", "f844")] if a in fu and r in fu}
    # S1-C (its pre-registration): the xe_mean fusion paired against S1-P, the joint fusion as secondary
    if "s1-c" in fu and "s1-p" in fu:
        xe = {a: fusion(ARMS / a, base, folds, "xe_mean") for a in ("s1-c", "s1-p")}
        report["s1c"] = {"primary_xe_fusion": compare(xe["s1-c"], xe["s1-p"], "fused_soft") | {
                             "rank1": float(xe["s1-c"]["fused_rank1"].mean() - xe["s1-p"]["fused_rank1"].mean())},
                         "joint_fusion": compare(fu["s1-c"], fu["s1-p"], "fused_soft"),
                         **{c: compare(fu["s1-c"], fu["s1-p"], c) for c in ("xe_contrast", "joint_contrast")}}
    report["n_spectra"] = {k: n_spec.filter(e).height for k, e in band.items()}
    out.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))
