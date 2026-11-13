"""Offline analysis of forward_probe exports (CPU; run through mlq: tens of millions of peak rows).

Ranking metric: the frozen protocol's (casmi.forward.ranking.ranking_metrics: all-query MRR@25 on same-formula
W1 lists, metric-key dedup, equal four-cell macro). Paired per-query bootstrap within cells for arm deltas.
Gate and evidence decompositions use the exported gate-free per-peak density d and gate logit t:
    spec_ll = sum_p w_p log((1 - g) e^d_p + g) - log(range),  g = sigmoid(t).

Writes data/tmp/weight_space_20261108/forward/analysis.json (+ per-arm per-query RR parquet).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.forward.ranking import CELLS, query_ranks, ranking_metrics

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "data/tmp/weight_space_20261108/forward"
P = F / "probe"


def boot(delta_by_cell: dict[str, np.ndarray], n=4000, seed=0):
    rng = np.random.default_rng(seed)
    est = float(np.mean([v.mean() for v in delta_by_cell.values()]))
    reps = np.zeros(n)
    for c, v in delta_by_cell.items():
        reps += v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    reps /= len(delta_by_cell)
    return {"delta_macro": est, "ci90": [float(np.quantile(reps, .05)), float(np.quantile(reps, .95))],
            "ci95": [float(np.quantile(reps, .025)), float(np.quantile(reps, .975))]}


def main() -> None:
    prep = json.loads((ROOT / "data/tmp/fcp/batches.json").read_text())
    idx = np.asarray(prep["candidate_indices"], dtype=int)
    queries = pl.read_parquet(ROOT / "data/tmp/fcp/dev_queries.parquet")
    cands = pl.read_parquet(ROOT / "data/tmp/fcp/dev_candidates.parquet")
    parts = sorted(P.glob("part[0-9]"), key=lambda p: int(p.name[4:]))
    arms = {}
    for p in parts:
        z = np.load(p / "arm_ll.npz")
        for k in z.files:
            arms[k] = arms.get(k, 0) + z[k]
    R: dict = {"arms": {}}

    def scores_of(item_ll):
        s = np.full(cands.height, np.nan)
        s[idx] = item_ll
        return s

    def rr_table(s):
        return query_ranks(queries, cands, s)

    base_rank = rr_table(scores_of(arms["base"]))
    base_rr = base_rank["rr25"].to_numpy()
    cell = base_rank["cell"].to_numpy()
    rrs = {"base": base_rr}

    def compare(name, item_ll):
        s = scores_of(item_ll)
        m = ranking_metrics(queries, cands, s)
        rr = rr_table(s)["rr25"].to_numpy()
        rrs[name] = rr
        d = {c: rr[cell == c] - base_rr[cell == c] for c in CELLS}
        out = {"macro_mrr25": m["ranking_macro_mrr25"], "macro_top1": m["ranking_macro_top1"],
               "cells": {c: m[f"ranking/{c}/mrr25"] for c in CELLS}, "vs_base": boot(d),
               "rescues": int(((rr > base_rr)).sum()), "losses": int(((rr < base_rr)).sum()),
               "np_delta": float(np.mean([d["npC2"].mean(), d["npC3"].mean()])),
               "pub_delta": float(np.mean([d["pubC2"].mean(), d["pubC3"].mean()]))}
        R["arms"][name] = out
        return out

    for k in arms:
        compare(k, arms[k])
    R["population"] = {c: int((cell == c).sum()) for c in CELLS}
    # Repro vs the exact evaluator.
    rp = F / "rank_repro/metrics.json"
    if rp.exists():
        R["rank_repro"] = json.loads(rp.read_text())
        ev = np.load(F / "rank_repro/scores_best_ema_5180.npy")
        s = scores_of(arms["base"])
        ok = np.isfinite(ev) & np.isfinite(s)
        R["probe_vs_evaluator"] = {"max_abs": float(np.abs(ev[ok] - s[ok]).max()), "median_abs": float(np.median(np.abs(ev[ok] - s[ok])))}
        for k in ("last_raw_6364", "last_ema_6364"):
            sc = np.load(F / f"rank_repro/scores_{k}.npy")
            rr = rr_table(sc)["rr25"].to_numpy()
            rrs[k] = rr
            R["arms"][k] = {"macro_mrr25": R["rank_repro"][k]["ranking_macro_mrr25"],
                            "vs_base": boot({c: rr[cell == c] - base_rr[cell == c] for c in CELLS})}

    # ---- Gate and evidence decomposition from the peak export.
    pk = {k: [] for k in ("d", "w", "owner", "spec_idx", "peak_j")}
    sp = {k: [] for k in ("t", "owner", "explained", "spec_ll", "n_frag", "n_rows", "lib", "domain", "n_atoms", "t_lib0", "t_lib1", "t_lib11")}
    offset = 0
    for p in parts:
        z = np.load(p / "peaks.npz")
        for k in pk:
            pk[k].append(z[k].astype(np.int64) + offset if k == "spec_idx" else z[k])
        y = np.load(p / "spectra.npz")
        for k in sp:
            if k in y.files:
                sp[k].append(y[k])
        offset += len(y["t"])
    pk = {k: np.concatenate(v) for k, v in pk.items()}
    sp = {k: np.concatenate(v) for k, v in sp.items() if v}
    # query index of each item (owner)
    cand_q = cands["qid"].to_numpy()[idx]  # item -> qid
    uq, item_qi = np.unique(cand_q, return_inverse=True)
    n_items = len(idx)
    # recompute spectrum-local order globally (robust to part splits)
    so = sp["owner"]
    order_local = np.zeros(len(so), np.int64)
    cnt = np.zeros(n_items, np.int64)
    for i, o in enumerate(so):
        order_local[i] = cnt[o]
        cnt[o] += 1
    nspec_max = int(order_local.max()) + 1
    t = sp["t"].astype(np.float64)
    g_spec = 1 / (1 + np.exp(-t))
    qs_key = item_qi[so] * nspec_max + order_local
    tq_mean = np.bincount(qs_key, weights=t, minlength=len(uq) * nspec_max) / np.maximum(np.bincount(qs_key, minlength=len(uq) * nspec_max), 1)
    # per peak
    d = pk["d"].astype(np.float64)
    w = pk["w"].astype(np.float64)
    own = pk["owner"].astype(np.int64)
    prow = pk["spec_idx"].astype(np.int64)
    assert (so[prow] == own).all()
    sl = order_local[prow]
    pq = item_qi[own]
    pkey2 = pq * nspec_max + sl
    g_own = g_spec[prow]

    def u(g):
        return np.logaddexp(np.log1p(-g) + d, np.log(g))  # log((1-g) e^d + g), d=-inf -> log g

    u_base = u(g_own)
    ll_base = np.bincount(own, weights=w * u_base, minlength=n_items)
    # check: spec_ll - sum w u is constant within (query, spectrum)  (= -log range)
    spec_sum = np.bincount(prow, weights=w * u_base, minlength=len(so))
    diff = sp["spec_ll"] - spec_sum
    dm = np.bincount(qs_key, weights=diff, minlength=len(uq) * nspec_max) / np.maximum(np.bincount(qs_key, minlength=len(uq) * nspec_max), 1)
    R["gate_formula_check_max_dev"] = float(np.abs(diff - dm[qs_key]).max())
    gq = 1 / (1 + np.exp(-tq_mean[pkey2]))
    variants = {"gate_query_mean": gq, "gate_global_median": np.full_like(d, 1 / (1 + np.exp(-np.median(t)))),
                "gate_floor_1e-3": np.full_like(d, 1e-3), "gate_floor_0.5": np.full_like(d, .5)}
    for name, gg in variants.items():
        ll_v = np.bincount(own, weights=w * u(gg), minlength=n_items)
        compare(name, ll_v)
    # within-query structure of the gate
    item_t = np.bincount(so, weights=t, minlength=n_items) / np.maximum(np.bincount(so, minlength=n_items), 1)
    item_expl = np.bincount(so, weights=sp["explained"], minlength=n_items) / np.maximum(np.bincount(so, minlength=n_items), 1)
    item_nf = np.bincount(so, weights=sp["n_frag"], minlength=n_items) / np.maximum(np.bincount(so, minlength=n_items), 1)
    item_nr = np.bincount(so, weights=sp["n_rows"], minlength=n_items) / np.maximum(np.bincount(so, minlength=n_items), 1)
    is_true = (cands["metric_key"].to_numpy()[idx] == pl.DataFrame({"qid": cand_q}).join(queries.select("qid", "metric_key"), on="qid", how="left")["metric_key"].to_numpy())
    df = pl.DataFrame({"q": item_qi, "t": item_t, "expl": item_expl, "ll": arms["base"], "nf": np.log(np.maximum(item_nf, 1)),
                       "nr": np.log(np.maximum(item_nr, 1)), "true": is_true})
    wq = df.group_by("q").agg(pl.corr("t", "expl", method="spearman").alias("t_expl"), pl.corr("t", "ll", method="spearman").alias("t_ll"),
                              pl.corr("nf", "ll", method="spearman").alias("nfrag_ll"), pl.corr("nr", "ll", method="spearman").alias("nform_ll"),
                              pl.corr("nr", "expl", method="spearman").alias("nform_expl"),
                              pl.col("t").std().alias("t_sd"), pl.col("ll").std().alias("ll_sd"))
    R["within_query_spearman_median"] = {c: float(wq[c].median()) for c in wq.columns if c != "q"}
    R["gate_t_quantiles"] = np.quantile(t, [.01, .1, .5, .9, .99]).tolist()
    R["gate_frac_abs_t_above_5.5"] = float((np.abs(t) > 5.5).mean())
    tr = df.filter(pl.col("true"))
    pct = df.with_columns(rt=pl.col("t").rank().over("q") / pl.len().over("q"), rnr=pl.col("nr").rank().over("q") / pl.len().over("q")).filter(pl.col("true"))
    R["truth_within_query_percentile"] = {"t": float(pct["rt"].mean()), "n_formulas": float(pct["rnr"].mean())}
    # library swaps: gate shift for np (lib 1) spectra
    if "t_lib0" in sp:
        lib = sp["lib"]
        for k in ("t_lib0", "t_lib11"):
            R[f"gate_shift_{k}_np_spectra"] = float((sp[k][lib == 1] - t[lib == 1]).mean())
        R["gate_shift_t_lib1_pub_spectra"] = float((sp["t_lib1"][lib != 1] - t[lib != 1]).mean())

    # ---- Evidence location: per (query, spectrum, peak) across that query's candidates.
    pj = pk["peak_j"].astype(np.int64)
    gkey = pkey2 * 128 + pj
    _, ginv = np.unique(gkey, return_inverse=True)
    G = ginv.max() + 1
    fin = np.isfinite(d)
    n_c = np.bincount(ginv, minlength=G)
    n_reach = np.bincount(ginv, weights=fin, minlength=G)
    reach = n_reach / n_c
    wg = np.bincount(ginv, weights=w, minlength=G) / n_c  # peak weight (same across candidates)
    ug = u(gq)  # common-gate contributions
    lg = np.log(gq)
    gain = ug - lg  # >= 0, gain over noise
    mean_gain_g = np.bincount(ginv, weights=gain, minlength=G) / n_c
    sd_gain_g = np.sqrt(np.maximum(np.bincount(ginv, weights=gain ** 2, minlength=G) / n_c - mean_gain_g ** 2, 0))
    cls = np.where(reach == 1, "all", np.where(reach == 0, "none", "some"))
    q_of_g = np.zeros(G, np.int64)
    q_of_g[ginv] = pq
    nq = len(uq)
    out = {}
    for cname in ("all", "some", "none"):
        m = cls == cname
        out[cname] = {"weight_share": float((wg[m]).sum() / wg.sum()),
                      "mean_gain_share": float((wg[m] * mean_gain_g[m]).sum() / (wg * mean_gain_g).sum()),
                      "between_candidate_sd_share": float((wg[m] * sd_gain_g[m]).sum() / (wg * sd_gain_g).sum())}
    R["evidence_by_peak_reach"] = out
    # ratio of a query's mean gain (formula-level, shared) to its between-candidate SD of ll
    item_gain = np.bincount(own, weights=w * gain, minlength=n_items)
    item_spec = np.bincount(so, minlength=n_items)
    dfq = pl.DataFrame({"q": item_qi, "gain": item_gain / np.maximum(item_spec, 1)}).group_by("q").agg(
        pl.col("gain").mean().alias("m"), pl.col("gain").std().alias("s"))
    R["per_query_mean_gain_over_noise_per_spectrum_median"] = float(dfq["m"].median())
    R["per_query_sd_gain_between_candidates_median"] = float(dfq["s"].median())
    # truth vs the best decoy above it: coverage vs density decomposition (common gate)
    ll_q = np.bincount(own, weights=w * ug, minlength=n_items)
    dfr = pl.DataFrame({"i": np.arange(n_items), "q": item_qi, "ll": ll_q, "true": is_true})
    tbest = dfr.filter(pl.col("true")).sort("ll", descending=True).unique("q", keep="first").select("q", ti="i", tll="ll")
    dbest = dfr.filter(~pl.col("true")).sort("ll", descending=True).unique("q", keep="first").select("q", di="i", dll="ll")
    jj = tbest.join(dbest, on="q").filter(pl.col("dll") > pl.col("tll"))
    ti = jj["ti"].to_numpy()
    di = jj["di"].to_numpy()
    # per peak contributions of truth and decoy
    pos_t = np.isin(own, ti)
    pos_d = np.isin(own, di)
    key_t = {o: k for k, o in enumerate(ti)}
    key_d = {o: k for k, o in enumerate(di)}
    gt = pd_ = None
    tmap = np.full(n_items, -1)
    tmap[ti] = np.arange(len(ti))
    dmap = np.full(n_items, -1)
    dmap[di] = np.arange(len(di))
    # align by (pair index, spectrum, peak)
    kt = tmap[own[pos_t]] * (nspec_max * 128) + sl[pos_t] * 128 + pj[pos_t]
    kd = dmap[own[pos_d]] * (nspec_max * 128) + sl[pos_d] * 128 + pj[pos_d]
    ot, od = np.argsort(kt), np.argsort(kd)
    assert (kt[ot] == kd[od]).all()
    ft, fd = fin[pos_t][ot], fin[pos_d][od]
    ct = (w * ug)[pos_t][ot]
    cd = (w * ug)[pos_d][od]
    delta = cd - ct  # decoy advantage per peak
    tot = delta.sum()
    R["decoy_over_truth_decomposition"] = {
        "queries_truth_beaten": int(len(ti)), "total_advantage": float(tot),
        "both_reach": float(delta[ft & fd].sum() / tot), "decoy_only": float(delta[~ft & fd].sum() / tot),
        "truth_only": float(delta[ft & ~fd].sum() / tot), "neither": float(delta[~ft & ~fd].sum() / tot)}
    del key_t, key_d, gt, pd_
    pl.DataFrame({k: v for k, v in rrs.items()} | {"cell": cell, "qid": base_rank["qid"].to_numpy()}).write_parquet(F / "arm_query_rr.parquet")
    (F / "analysis.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: (v["macro_mrr25"], v["vs_base"]) for k, v in R["arms"].items()}, indent=1))
    print(json.dumps({k: v for k, v in R.items() if k not in ("arms", "rank_repro")}, indent=1))


if __name__ == "__main__":
    main()
