"""Phase-2 inv_objective: the inverse scores on the eval candidate pools (CPU; no model execution).

Reads `data/eval_v2g/pool.parquet` (one row per (qid, ik14), 10 ppm window, ~13k candidates and ~30 formulas per
query) with the existing inverse scores of A3 (`v3_mined8x`, `data/tmp/w2_p1_20261022/scores/inv_v3_mined8x_g.parquet`)
and W1 (`v3_frag`, `data/eval_v2g/scores/inv_v3_frag.parquet`); inv = scale * cosine (training logit units), xe =
cross head, joint = inv + xe. For truth-present queries (truth score = max over its rows):
  - rank / MRR@25 of the truth among all candidates and among its own formula, by pool;
  - who outranks the truth: same formula vs other formula, by provenance (database, generated-only, guided-only);
  - whether those competitors exist anywhere in the training negative tables (by key, see caveat in findings);
  - softmax over the pool at the trained temperature and at multipliers tau (NLL-optimal tau), calibration;
  - within-query correlation of inv and xe, where each wins;
  - margin histograms (competitor - truth) for comparison with the training negatives (same bins);
  - a sample of truths and competitors with SMILES for the Tanimoto comparison (`p2_inv_objective_sim.py`).

    CUDA_VISIBLE_DEVICES= uv run python -m scripts.weight_space.p2_inv_objective_pool
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import polars as pl

from scripts.weight_space.inverse_common import ROOT, log

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_objective"
if os.environ.get("P2_LIMIT"):
    OUT = OUT / "smoke"
    OUT.mkdir(exist_ok=True)
SCORES = {"m8": ROOT / "data/tmp/w2_p1_20261022/scores/inv_v3_mined8x_g.parquet",
          "frag": ROOT / "data/eval_v2g/scores/inv_v3_frag.parquet"}
BINS = np.arange(-100.0, 30.01, 0.5)
LIMIT = int(os.environ.get("P2_LIMIT", "0"))  # smoke test: a few queries per pool
TAUS = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5])
PARTS = os.environ.get("P2_PARTS", "ranks,calib,corr").split(",")


def seg_lse(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
    m = np.maximum.reduceat(x, starts)
    n = np.diff(np.r_[starts, len(x)])
    safe = np.where(np.isfinite(m), m, 0.0)  # a segment of only -inf (no competitor of the kind): lse -inf
    with np.errstate(divide="ignore"):
        return safe + np.log(np.add.reduceat(np.exp(x - np.repeat(safe, n)), starts))


def main():
    t0 = time.time()
    cols = ["qid", "ik14", "formula", "mono", "is_true", "in_pubchem", "in_coconut", "in_lotus", "in_library",
            "generated", "guided"]
    p = pl.read_parquet(ROOT / "data/eval_v2g/pool.parquet", columns=cols).with_row_index("row")
    if LIMIT:
        p = p.filter(pl.col("qid").is_in(np.r_[0:LIMIT, 1000:1000 + LIMIT, 2000:2000 + LIMIT].tolist()))
    for tag, path in SCORES.items():
        s = pl.read_parquet(path, columns=["qid", "ik14", "inv_mean", "xe_mean"])
        if LIMIT:
            s = s[p["row"].to_numpy()]
        assert (s["qid"] == p["qid"]).all() and (s["ik14"] == p["ik14"]).all()
        p = p.with_columns(s["inv_mean"].alias(f"{tag}_inv"), s["xe_mean"].alias(f"{tag}_xe"))
        p = p.with_columns((pl.col(f"{tag}_inv") + pl.col(f"{tag}_xe")).alias(f"{tag}_joint"))
        del s
    assert p["qid"].is_sorted()
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["pool", "cls"]).with_row_index("qid")
    q = q.with_columns(pl.col("qid").cast(pl.UInt32))
    db = pl.col("in_pubchem") | pl.col("in_coconut") | pl.col("in_lotus") | pl.col("in_library")
    p = p.with_columns(
        pl.when(db).then(pl.lit("db")).when(pl.col("generated")).then(pl.lit("gen")).when(pl.col("guided"))
        .then(pl.lit("guided")).otherwise(pl.lit("other")).alias("prov"))
    kinds = [f"{m}_{k}" for m in SCORES for k in ("inv", "xe", "joint")]
    truth = (p.filter(pl.col("is_true")).group_by("qid")
             .agg(*[pl.col(k).max().alias(f"t_{k}") for k in kinds], pl.col("formula").first().alias("t_formula"),
                  pl.col("mono").first().alias("t_mono"), pl.col("prov").first().alias("t_prov")))
    p = p.join(truth, on="qid", how="inner").join(q, on="qid").sort("qid", "row")
    log(f"loaded {p.height} rows of {truth.height} truth-present queries ({time.time() - t0:.0f}s)")
    p = p.with_columns((pl.col("formula") == pl.col("t_formula")).alias("sf"),
                       ((pl.col("mono") - pl.col("t_mono")).abs() / pl.col("t_mono") * 1e6).alias("dppm"))
    p = p.drop("t_formula", "t_mono", "in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided")
    comp = ~pl.col("is_true")
    res: dict = {"n_queries": truth.height}

    if "ranks" in PARTS:
        # Pool composition relative to the truth.
        comp_stats = (p.group_by("qid").agg(pl.first("pool"), pl.first("cls"), pl.len().alias("n"),
                                           (comp & pl.col("sf")).sum().alias("n_sf"),
                                           pl.col("formula").n_unique().alias("n_formulas"), pl.first("t_prov"))
                      .sort("qid"))
        res["composition"] = comp_stats.group_by("pool").agg(
            pl.len(), pl.col("n").median(), pl.col("n_sf").median(), (pl.col("n_sf") / pl.col("n")).median().alias("sf_share"),
            pl.col("n_formulas").median()).sort("pool").to_dicts()

        # Ranks and who outranks the truth.
        per_q = [comp_stats]
        for k in kinds:
            above = comp & (pl.col(k) > pl.col(f"t_{k}"))
            tied = comp & (pl.col(k) == pl.col(f"t_{k}"))
            agg = [(above.sum() + 0.5 * tied.sum() + 1).alias(f"rank_{k}"),
                   ((above | tied) & pl.col("sf")).sum().alias(f"rank_sf_{k}")]
            for sf in (True, False):
                for prov in ("db", "gen", "guided", "other"):
                    agg.append((above & (pl.col("sf") == sf) & (pl.col("prov") == prov)).sum()
                               .alias(f"above_{'sf' if sf else 'xf'}_{prov}_{k}"))
            per_q.append(p.group_by("qid").agg(agg).sort("qid").drop("qid"))
        per_q = pl.concat(per_q, how="horizontal")
        for k in kinds:
            per_q = per_q.with_columns(
                pl.when(pl.col(f"rank_{k}") <= 25).then(1 / pl.col(f"rank_{k}")).otherwise(0.0).alias(f"rr25_{k}"),
                (1 / (pl.col(f"rank_sf_{k}") + 1)).alias(f"rr_sf_{k}"))
        per_q.write_parquet(OUT / "pool_per_query.parquet")
        summary = []
        for pool in ("np", "e180", "pub"):
            d = per_q.filter(pl.col("pool") == pool)
            row = {"pool": pool, "n": d.height}
            for k in kinds:
                row[f"mrr25_{k}"] = d[f"rr25_{k}"].mean()
                row[f"rr_sf_{k}"] = d[f"rr_sf_{k}"].mean()
                row[f"top25_{k}"] = (d[f"rank_{k}"] <= 25).mean()
                ab = {c: d[c].sum() for c in d.columns if c.startswith("above_") and c.endswith(k)}
                tot = sum(ab.values())
                row[f"above_share_{k}"] = {c[len("above_"):-len(k) - 1]: v / max(tot, 1) for c, v in ab.items()}
                # Truth outranked only by other formulas vs by same-formula candidates, among queries with rank > 1.
                lost = d.filter(pl.col(f"rank_{k}") > 1)
                sfa = sum(lost[f"above_sf_{pv}_{k}"] for pv in ("db", "gen", "guided", "other"))
                row[f"lost_only_xf_{k}"] = float((sfa == 0).mean()) if lost.height else None
                # Among the top 25 above-truth slots (what MRR@25 cares about): approximated by queries with rank <= 50.
            summary.append(row)
        res["summary"] = summary
        log(f"ranks done ({time.time() - t0:.0f}s)")

        # Margin histograms (competitor - truth) by category, A3 and W1 inv and xe.
        hists = {}
        for k in ("m8_inv", "m8_xe", "frag_inv", "frag_xe"):
            for cat, cond in {"sf_db": comp & pl.col("sf") & (pl.col("prov") == "db"),
                              "sf_nondb": comp & pl.col("sf") & (pl.col("prov") != "db"),
                              "xf_db": comp & ~pl.col("sf") & (pl.col("prov") == "db"),
                              "xf_nondb": comp & ~pl.col("sf") & (pl.col("prov") != "db")}.items():
                for pool in ("np", "e180", "pub"):
                    m = p.filter(cond & (pl.col("pool") == pool)).select(pl.col(k) - pl.col(f"t_{k}"))[:, 0].to_numpy()
                    hists[f"{k}|{cat}|{pool}"] = np.histogram(np.clip(m, BINS[0], BINS[-1] - 1e-3), BINS)[0].tolist()
        res["hist_bins"] = BINS.tolist()
        log(f"hists done ({time.time() - t0:.0f}s)")

    if "ranks" not in PARTS:
        per_q = pl.read_parquet(OUT / "pool_per_query.parquet")
    if "calib" in PARTS:
        # A subsample of queries (all np, 300 e180, 400 pub) keeps the job inside the time limit.
        rng0 = np.random.default_rng(0)
        keepq = []
        for pool_, nq in (("np", 10**6), ("e180", 300), ("pub", 400)):
            qs_ = per_q.filter(pl.col("pool") == pool_)["qid"].to_numpy()
            keepq += rng0.choice(qs_, min(nq, len(qs_)), replace=False).tolist()
        p = p.filter(pl.col("qid").is_in(keepq))
        per_q = per_q.filter(pl.col("qid").is_in(keepq))
        log(f"calibration on {len(keepq)} queries, {p.height} rows")
        # Softmax over the whole pool (and over the truth's formula only): NLL at multipliers tau, calibration.
        qid = p["qid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
        qids = qid[starts]
        is_true = p["is_true"].to_numpy()
        sf = p["sf"].to_numpy()
        pq = per_q.sort("qid")
        assert (pq["qid"].to_numpy() == qids).all()
        pools = pq["pool"].to_numpy()
        calib = {}
        for k in kinds:
            s = p[k].to_numpy().astype(np.float64)
            ts = p[f"t_{k}"].to_numpy()[starts].astype(np.float64)
            # collapse multiple truth rows to one (max): competitors are non-truth rows plus one truth.
            x = np.where(is_true, -np.inf, s)
            sub_sf = np.where(is_true | ~sf, -np.inf, s)
            out = {}
            for name, xx in (("all", x), ("sf", sub_sf)):
                nll = []
                for tau in TAUS:
                    lse_c = seg_lse(tau * xx, starts)
                    lse = np.logaddexp(lse_c, tau * ts)
                    nll.append(lse - tau * ts)
                nll = np.array(nll)  # (taus, queries)
                out[name] = {pool: {"nll": nll[:, pools == pool].mean(1).tolist()} for pool in ("np", "e180", "pub")}
                for pool in ("np", "e180", "pub"):
                    i1 = int(np.argmin(np.abs(TAUS - 1.0)))
                    v = nll[:, pools == pool].mean(1)
                    out[name][pool]["tau_opt"] = float(TAUS[np.argmin(v)])
                    out[name][pool]["nll_at_1"] = float(v[i1])
                    out[name][pool]["nll_opt"] = float(v.min())
                    out[name][pool]["p_truth_median_at_1"] = float(np.median(np.exp(-nll[i1, pools == pool])))
            # Calibration at tau = 1 over the whole pool: top-1 probability vs top-1 correctness.
            lse_c = seg_lse(x, starts)
            lse = np.logaddexp(lse_c, ts)
            top_c = np.maximum.reduceat(x, starts)
            top = np.maximum(top_c, ts)
            p_top = np.exp(top - lse)
            correct = ts >= top_c
            ent_bins = np.linspace(0, 1, 11)
            rel = []
            for a, b in zip(ent_bins[:-1], ent_bins[1:]):
                m = (p_top >= a) & (p_top < b + (b == 1))
                rel.append({"lo": a, "hi": b, "n": int(m.sum()), "p_top": float(p_top[m].mean()) if m.any() else None,
                            "acc": float(correct[m].mean()) if m.any() else None})
            out["reliability"] = rel
            out["ece"] = float(sum(r["n"] * abs(r["p_top"] - r["acc"]) for r in rel if r["n"]) / len(p_top))
            out["mean_p_top"] = float(p_top.mean())
            out["acc_top"] = float(correct.mean())
            calib[k] = out
            log(f"calibration {k} ({time.time() - t0:.0f}s)")
        res["calibration"] = calib
        res["taus"] = TAUS.tolist()
        log(f"calibration done ({time.time() - t0:.0f}s)")

    if "corr" in PARTS:
        # Within-query correlation of retrieval and cross scores (A3, W1), all candidates and the truth's formula.
        corr = {}
        for m in SCORES:
            c_all = p.group_by("qid").agg(pl.corr(f"{m}_inv", f"{m}_xe", method="spearman").alias("r"),
                                          pl.first("pool"))
            c_sf = (p.filter(pl.col("sf")).group_by("qid")
                    .agg(pl.corr(f"{m}_inv", f"{m}_xe", method="spearman").alias("r"), pl.first("pool"), pl.len()))
            c_sf = c_sf.filter(pl.col("len") >= 10)
            corr[m] = {"all": c_all.group_by("pool").agg(pl.col("r").median()).sort("pool").to_dicts(),
                       "sf": c_sf.group_by("pool").agg(pl.col("r").median(), pl.len()).sort("pool").to_dicts()}
            # Where each wins: truth rank by inv vs xe.
            wins = {}
            for scope, rk in (("all", "rank"), ("sf", "rank_sf")):
                a, b = per_q[f"{rk}_{m}_inv"], per_q[f"{rk}_{m}_xe"]
                wins[scope] = {pool: {"inv_better": float(((a < b) & (per_q["pool"] == pool)).sum()),
                                      "xe_better": float(((a > b) & (per_q["pool"] == pool)).sum()),
                                      "tie": float(((a == b) & (per_q["pool"] == pool)).sum())}
                               for pool in ("np", "e180", "pub")}
            corr[m]["wins"] = wins
            # Combination weight readout (descriptive; MRR@25 of inv + a * xe over the whole pool).
            combo = {}
            for a in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 1e3):
                sc = p[f"{m}_inv"] + a * p[f"{m}_xe"]
                ts = (pl.DataFrame({"qid": p["qid"], "s": sc, "t": p["is_true"]}).filter(pl.col("t"))
                      .group_by("qid").agg(pl.col("s").max().alias("ts")))
                d = pl.DataFrame({"qid": p["qid"], "s": sc, "t": p["is_true"]}).join(ts, on="qid")
                r = d.group_by("qid").agg(((~pl.col("t")) & (pl.col("s") > pl.col("ts"))).sum().alias("ab")).join(
                    per_q.select("qid", "pool"), on="qid")
                r = r.with_columns(pl.when(pl.col("ab") < 25).then(1 / (pl.col("ab") + 1)).otherwise(0.0).alias("rr"))
                combo[str(a)] = r.group_by("pool").agg(pl.col("rr").mean()).sort("pool").to_dicts()
            corr[m]["combo_mrr25"] = combo
        res["inv_vs_xe"] = corr
        log(f"correlation done ({time.time() - t0:.0f}s)")

    if "ranks" in PARTS:
        # Are the competitors that outrank the truth (A3 inv, top 10 per query) in any training negative table?
        top = (p.filter(comp & (pl.col("m8_inv") > pl.col("t_m8_inv")))
               .sort(["qid", "m8_inv"], descending=[False, True]).group_by("qid").head(10))
        keys = {}
        for name, table in (("decoys", "data/decoys/decoys.parquet"), ("hard", "data/decoys/hard.parquet"),
                            ("mined", "data/decoys/mined.parquet"), ("foreign", "data/decoys/foreign.parquet"),
                            ("corpus", "data/corpus/structures.parquet")):
            keys[name] = pl.read_parquet(ROOT / table, columns=["key"])["key"].unique()
        member = {}
        for name, ks in keys.items():
            top = top.with_columns(pl.col("ik14").is_in(ks.implode()).alias(f"in_{name}"))
        for pool in ("np", "e180", "pub"):
            d = top.filter(pl.col("pool") == pool)
            member[pool] = {f"{c}|{g}": float(d.filter(pl.col("prov") == g)[c].mean()) if d.filter(pl.col("prov") == g).height else None
                            for c in [f"in_{n}" for n in keys] for g in ("db", "gen", "guided")}
            member[pool]["n"] = d.height
            member[pool]["prov_share"] = d.group_by("prov").len().with_columns(pl.col("len") / d.height).to_dicts()
            member[pool]["sf_share"] = float(d["sf"].mean())
            member[pool]["dppm_xf_median"] = float(d.filter(~pl.col("sf"))["dppm"].median() or np.nan)
        res["top_competitor_membership"] = member
        # Truths themselves in the training negative tables (should be none: held out) - sanity.
        tr = p.filter(pl.col("is_true")).select("qid", "ik14").unique()
        res["truth_in_tables"] = {n: float(tr["ik14"].is_in(ks.implode()).mean()) for n, ks in keys.items()}
        log(f"membership done ({time.time() - t0:.0f}s)")

        # Sample for the Tanimoto comparison: per pool 200 queries: truth, top-10 above-truth competitors (A3 inv),
        # 10 random same-formula competitors.
        rng = np.random.default_rng(0)
        sel = []
        for pool in ("np", "e180", "pub"):
            qs = per_q.filter(pl.col("pool") == pool)["qid"].to_numpy()
            sel += rng.choice(qs, min(200, len(qs)), replace=False).tolist()
        ps = p.filter(pl.col("qid").is_in(sel))
        t_rows = ps.filter(pl.col("is_true")).group_by("qid").agg(pl.col("row").first()).with_columns(pl.lit("truth").alias("role"))
        a_rows = (top.filter(pl.col("qid").is_in(sel)).select("qid", "row").with_columns(pl.lit("above").alias("role")))
        r_rows = (ps.filter(comp & pl.col("sf")).sample(fraction=1.0, shuffle=True, seed=0).group_by("qid").head(10).select("qid", "row")
                  .with_columns(pl.lit("rand_sf").alias("role")))
        samp = pl.concat([t_rows.select("qid", "row", "role"), a_rows, r_rows])
        smi = (pl.scan_parquet(ROOT / "data/eval_v2g/pool.parquet").select("smiles").with_row_index("row")
               .filter(pl.col("row").is_in(samp["row"].implode())).collect())
        samp = samp.join(smi, on="row").join(p.select("row", "prov", "sf", "pool", "m8_inv", "t_m8_inv"), on="row")
        samp.write_parquet(OUT / "pool_sim_sample.parquet")
    (OUT / f"pool_results_{'_'.join(PARTS)}.json").write_text(json.dumps(res, indent=1, default=float))
    if "ranks" in PARTS:
        (OUT / "pool_hists.json").write_text(json.dumps(hists))
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
