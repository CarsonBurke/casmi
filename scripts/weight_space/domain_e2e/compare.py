"""Inverse domain remap, end to end: arm vs A3 control, per query expected-tie RR@25 mixed with the NP-cleared list
(share NON_NP_SHARE, as `casmi.studies.poe.a3_rr`), read out with `casmi.studies.poe.readout` (headline `wh`,
LB-mix, per pool/class cells, (pool, cls)-stratified paired bootstrap 90% CI). e180 has headline weight 0, so its
cells are read with unit weights in a second readout.

    uv run python -m scripts.weight_space.domain_e2e.compare      (main src; CPU, ~10 GB)
"""
import json

import numpy as np
import polars as pl

from casmi.eval.report import NON_NP_SHARE
from casmi.metric import expected_rr
from casmi.studies import poe
from scripts.weight_space.poe_read import ROOT

D = ROOT / "data/tmp/weight_space_20261108/domain_e2e"
P1 = ROOT / "data/tmp/w2_p1_20261022"
PAIRS = {  # stage: (arm ranked file, control ranked file)
    "stage1": (D / "ranked_remap_stage1.parquet", P1 / "ranked_mined8x_hn_nosid_g.parquet"),
    "lgbm_s2": (D / "ranked_remap_s2_fit.parquet", ROOT / "data/tmp/a3_artifact_20261025/ranked_mined8x_g_s2_env_fit.parquet"),
}
POE = {  # recipe: (arm OOF, control OOF); both per query in sorted-qid order on the same fold map
    "poe_v2": (D / "poe/poe_v2_oof_0.03.npy", ROOT / "data/tmp/poe_20261105/poe_v2_oof_0.03.npy"),
    "full_lme_dppm": (D / "poe/full_lme_dppm_oof_0.03.npy", ROOT / "data/tmp/stage2_repair_20261108/full_lme_dppm_oof_0.03.npy"),
}


def query_rr(path, qids):
    """Expected-tie RR@25 per query (as-is and cleared mixed), truth = best-scored truth row; 0 if no truth row."""
    t = pl.scan_parquet(path).select("qid", "is_true", "rank_score", "rank_score_non_np")
    out = {}
    for col in ("rank_score", "rank_score_non_np"):
        best = t.filter("is_true").group_by("qid").agg(b=pl.col(col).max())
        cnt = (t.filter(~pl.col("is_true")).join(best, on="qid")
               .group_by("qid").agg(better=(pl.col(col) > pl.col("b")).sum(), tied=(pl.col(col) == pl.col("b")).sum())
               .collect())
        j = pl.DataFrame({"qid": qids}).join(cnt, on="qid", how="left")
        rr = expected_rr(j["better"].fill_null(0).to_numpy(), j["tied"].fill_null(0).to_numpy())
        has = pl.DataFrame({"qid": qids}).join(best.collect(), on="qid", how="left")["b"].is_not_null().to_numpy()
        out[col] = np.where(has, rr, 0.0)
    return (1 - NON_NP_SHARE) * out["rank_score"] + NON_NP_SHARE * out["rank_score_non_np"]


def reads(q, arm, ctl):
    r = poe.readout(q, arm, ctl)
    unit = poe.readout(q.with_columns(wh=pl.lit(1.0)), arm, ctl, lb=False)["cells"]  # e180 and unweighted cells
    return {"headline": {k: r[k] for k in ("headline", "ref_headline", "delta", "delta_ci90")},
            "lb_mix": r["lb_mix"], "cells_weighted": r["cells"], "cells_unweighted": unit,
            "changed_queries": r["changed_queries"]}


def pooled(q, arm, ctl, rng, n=4000):
    """Unweighted mean delta per pool with a within-pool query bootstrap (90% CI)."""
    out = {}
    for p in ("np", "pub", "e180"):
        d = (arm - ctl)[(q["pool"] == p).to_numpy()]
        reps = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        out[p] = {"n": int(len(d)), "arm": float(arm[(q["pool"] == p).to_numpy()].mean()),
                  "ctl": float(ctl[(q["pool"] == p).to_numpy()].mean()), "delta": float(d.mean()),
                  "ci90": [float(np.quantile(reps, .05)), float(np.quantile(reps, .95))]}
    return out


def main():
    q = (pl.read_parquet(poe.QUERIES).with_columns(pl.col("wh").fill_null(0.0))
         .join(pl.read_parquet(poe.FOLDS), on="qid", how="inner").sort("qid"))
    qids = q["qid"].to_numpy()
    rng = np.random.default_rng(0)
    res = {}
    for name, (a, c) in PAIRS.items():
        if not a.exists():
            continue
        arm, ctl = query_rr(a, qids), query_rr(c, qids)
        res[name] = {"pools_unweighted": pooled(q, arm, ctl, rng)} | reads(q, arm, ctl)
        np.save(D / f"rr_{name}_arm.npy", arm)
        np.save(D / f"rr_{name}_ctl.npy", ctl)
    for name, (a, c) in POE.items():
        if a.exists():
            arm, ctl = np.load(a), np.load(c)
            res[name] = {"pools_unweighted": pooled(q, arm, ctl, rng)} | reads(q, arm, ctl)
    (D / "compare.json").write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        print(name, "headline", round(r["headline"]["ref_headline"], 4), "->", round(r["headline"]["headline"], 4),
              "| LB-mix d", round(r["lb_mix"]["delta"], 4), [round(x, 4) for x in r["lb_mix"]["delta_ci90"]],
              "|", {p: (round(v["delta"], 4), [round(x, 4) for x in v["ci90"]]) for p, v in r["pools_unweighted"].items()})


if __name__ == "__main__":
    main()
