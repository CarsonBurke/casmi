"""Phase-2 fwd CPU analysis of p2_fwd_iso / p2_fwd_grad / p2_fwd_readout outputs (mlq CPU job).

Writes data/tmp/weight_space_20261108/phase2/fwd/analysis.json. Bootstrap: over truth molecules (queries of one
molecule resampled together), 2,000 replicates, 90% intervals.
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl

from casmi.spectra import SpectrumStore
from scripts.weight_space.p2_fwd_common import ITEM_H, ITEM_K, ITEM_W, OUT, POPS, ROOT, peak_table

NB = 2000
RNG = np.random.default_rng(0)


def boot_ratio(num: np.ndarray, den: np.ndarray, cluster: np.ndarray, n=NB):
    """ratio of sums with a cluster bootstrap."""
    u, inv = np.unique(cluster, return_inverse=True)
    sn = np.bincount(inv, num, len(u))
    sd = np.bincount(inv, den, len(u))
    est = sn.sum() / sd.sum()
    reps = []
    for _ in range(n):
        i = RNG.integers(0, len(u), len(u))
        reps.append(sn[i].sum() / sd[i].sum())
    return {"est": float(est), "ci90": [float(np.quantile(reps, .05)), float(np.quantile(reps, .95))]}


def boot_mean(x: np.ndarray, cluster: np.ndarray, n=NB):
    return boot_ratio(x, np.ones_like(x, dtype=float), cluster, n)


def rank_metrics(df: pl.DataFrame, score: str) -> pl.DataFrame:
    """Per query: truth rank among its units by `score` (ties against the truth), AUC (share of isomers beaten)."""
    t = df.filter(pl.col("truth")).select("query", pl.col(score).alias("_ts"))
    return (df.join(t, on="query").group_by("query", maintain_order=True)
            .agg(rank=(pl.col(score) >= pl.col("_ts")).sum(),
                 beaten=((pl.col(score) < pl.col("_ts")) & ~pl.col("truth")).sum(),
                 n_iso=(~pl.col("truth")).sum()))
    # rank counts the truth itself


def summarise_rank(r: pl.DataFrame, mol_of_q: dict) -> dict:
    cl = np.array([mol_of_q[q] for q in r["query"].to_list()])
    rank = r["rank"].to_numpy()
    auc = (r["beaten"] / r["n_iso"]).to_numpy()
    return {"top1": boot_mean((rank == 1).astype(float), cl), "mrr": boot_mean(1.0 / rank, cl), "auc": boot_mean(auc, cl),
            "n": int(len(r))}


def spearman_within(df: pl.DataFrame, a: str, b: str, by: str = "query") -> np.ndarray:
    g = df.group_by(by).agg(pl.corr(pl.col(a).rank(), pl.col(b).rank()).alias("r"))
    r = g["r"].to_numpy()
    return r[np.isfinite(r)]


def main() -> None:
    R: dict = {}
    iso = OUT / "iso"
    units = pl.read_parquet(iso / "units.parquet").with_columns(pl.col("unit").cast(pl.Int64))
    uo = np.load(iso / "unit_out.npz")
    sp = SpectrumStore()
    units = units.with_columns(spec_ll=pl.Series(uo["spec_ll"]), t=pl.Series(uo["t"]), explained=pl.Series(uo["explained"]),
                               n_slot=pl.Series(uo["n_slot"]), n_row=pl.Series(uo["n_row"]))
    assert units["spec_ll"].is_nan().sum() == 0
    spec = units["spec"].to_numpy()
    units = units.with_columns(log_range=pl.Series(np.log(sp.precursor_mz[spec] + 2.0)), domain=pl.Series(sp.domain_id[spec]),
                               adduct=pl.Series(np.array(sp.adducts.names)[sp.adduct_id[spec]]))
    mol_of_q = dict(units.filter(pl.col("truth")).select("query", "mol").iter_rows())
    R["population"] = {p: {"queries": int(units.filter((pl.col("pop") == p) & pl.col("truth")).height),
                           "molecules": int(units.filter((pl.col("pop") == p) & pl.col("truth"))["mol"].n_unique()),
                           "median_iso": float(units.filter((pl.col("pop") == p) & pl.col("truth"))["n_iso"].median())}
                       for p in POPS}
    # ---------------- Q1/Q2: spectrum-level decomposition and isomer ranks
    tr = units.filter(pl.col("truth")).select("query", "pop", "mol", "log_range", "domain", ll_t=pl.col("spec_ll"), t_t=pl.col("t"),
                                              expl_t=pl.col("explained"))
    im = units.filter(~pl.col("truth")).group_by("query").agg(ll_i=pl.col("spec_ll").mean(), ll_imax=pl.col("spec_ll").max(),
                                                               ll_isd=pl.col("spec_ll").std())
    q = tr.join(im, on="query").with_columns(G=pl.col("ll_t") + pl.col("log_range"), C=pl.col("ll_t") - pl.col("ll_i"),
                                             Cmax=pl.col("ll_t") - pl.col("ll_imax"))
    R["Q1"] = {}
    for p in POPS:
        x = q.filter(pl.col("pop") == p)
        cl = x["mol"].to_numpy()
        R["Q1"][p] = {"f_C_over_G": boot_ratio(x["C"].to_numpy(), x["G"].to_numpy(), cl),
                      "mean_G": boot_mean(x["G"].to_numpy(), cl), "mean_C": boot_mean(x["C"].to_numpy(), cl),
                      "mean_C_vs_best_isomer": boot_mean(x["Cmax"].to_numpy(), cl),
                      "median_isomer_sd": float(x["ll_isd"].median()), "frac_C_negative": float((x["C"] < 0).mean())}
    R["Q2"] = {}
    for p in POPS:
        r = rank_metrics(units.filter(pl.col("pop") == p), "spec_ll")
        R["Q2"][p] = summarise_rank(r, mol_of_q)
    # train vs val difference in f (bootstrap independent)
    # ---------------- per-peak decomposition (Q3)
    pk = np.load(iso / "peaks.npz")
    P = pl.DataFrame({k: pk[k] for k in pk.files}).with_columns(pl.col("unit").cast(pl.Int64), pl.col("j").cast(pl.Int32))
    P = P.join(units.select("unit", "query", "truth", "pop", "log_range"), on="unit")
    pt = peak_table(units, sp).with_columns(pl.col("query").cast(pl.Int64), pl.col("j").cast(pl.Int32))
    # weight check: w = sqrt(intensity) share
    pt = pt.with_columns(w_re=pl.col("inten").sqrt() / pl.col("inten").sqrt().sum().over("query"))
    Pt = P.filter(pl.col("truth")).select("query", "j", "pop", "log_range", "w", ll_t=pl.col("peak_ll"), d_t=pl.col("dens"),
                                          pi_t=pl.col("pi"))
    Pi = P.filter(~pl.col("truth")).group_by("query", "j").agg(
        ll_i=pl.col("peak_ll").mean(), reach_i=pl.col("dens").is_finite().mean(), reach_any=pl.col("dens").is_finite().any())
    PP = Pt.join(Pi, on=["query", "j"]).join(pt.select("query", "j", "mz", "inten", "prec", "relm", "irank", "w_re"), on=["query", "j"])
    R["weight_check_max_abs"] = float((PP["w"] - PP["w_re"]).abs().max())
    PP = PP.with_columns(reach_t=pl.col("d_t").is_finite(),
                         g=pl.col("w") * (pl.col("ll_t") + pl.col("log_range")), c=pl.col("w") * (pl.col("ll_t") - pl.col("ll_i")))
    mol_col = pl.col("query").replace_strict(mol_of_q, return_dtype=pl.Int64)
    PP = PP.with_columns(mol=mol_col)
    cats = {
        "mass": pl.when(pl.col("prec")).then(pl.lit("precursor")).when(pl.col("relm") > .5).then(pl.lit("high>0.5"))
        .otherwise(pl.lit("low<=0.5")),
        "reach": pl.when(pl.col("reach_t") & (pl.col("reach_i") == 1)).then(pl.lit("truth+all_iso"))
        .when(pl.col("reach_t") & (pl.col("reach_i") > 0)).then(pl.lit("truth+some_iso"))
        .when(pl.col("reach_t")).then(pl.lit("truth_only"))
        .when(pl.col("reach_any")).then(pl.lit("iso_only")).otherwise(pl.lit("nobody")),
        "irank": pl.when(pl.col("irank") == 1).then(pl.lit("1")).when(pl.col("irank") <= 5).then(pl.lit("2-5"))
        .when(pl.col("irank") <= 20).then(pl.lit("6-20")).otherwise(pl.lit("21+")),
        "mass_x_reach": pl.when(pl.col("prec")).then(pl.lit("precursor")).when(~pl.col("reach_t")).then(pl.lit("unreached_by_truth"))
        .when(pl.col("relm") > .5).then(pl.lit("reached_high")).otherwise(pl.lit("reached_low")),
    }
    R["Q3"] = {}
    for p in POPS:
        x = PP.filter(pl.col("pop") == p)
        totG, totC = float(x["g"].sum()), float(x["c"].sum())
        out = {"total_G": totG, "total_C": totC}
        for cn, expr in cats.items():
            y = x.with_columns(cat=expr)
            tab = {}
            for (cv,), z in y.group_by("cat"):
                cl = z["mol"].to_numpy()
                # share of C with cluster bootstrap: numerator category C per molecule over all-category C per molecule
                allc = x.group_by("mol").agg(pl.col("c").sum(), pl.col("g").sum())
                zc = z.group_by("mol").agg(pl.col("c").sum().alias("cc"), pl.col("g").sum().alias("gg"), pl.col("w").sum().alias("ww"))
                m = allc.join(zc, on="mol", how="left").fill_null(0.0)
                tab[cv] = {"share_G": boot_ratio(m["gg"].to_numpy(), m["g"].to_numpy(), m["mol"].to_numpy()),
                           "share_C": boot_ratio(m["cc"].to_numpy(), m["c"].to_numpy(), m["mol"].to_numpy()),
                           "share_w": float(z["w"].sum() / x["w"].sum()), "n_peaks": int(z.height),
                           "C_per_unit_w": float(z["c"].sum() / max(z["w"].sum(), 1e-12)),
                           "G_per_unit_w": float(z["g"].sum() / max(z["w"].sum(), 1e-12))}
                del cl
            out[cn] = tab
        R["Q3"][p] = out
    # ---------------- Q5: gate
    U = units.with_columns(dummy=pl.lit(0))
    cov = P.group_by("unit").agg(cov_w=(pl.col("w") * pl.col("dens").is_finite()).sum())
    U = U.join(cov, on="unit")
    R["Q5"] = {}
    gate_t = U.filter(pl.col("truth")).select("query", t_truth=pl.col("t"))
    Pg = P.join(gate_t, on="query")
    # rescoring with the gate fixed to the truth's value: ll_p = logaddexp(d - log range + log(1-g), log g - log range)
    g_fix = Pg["t_truth"].to_numpy()
    dfree = Pg["dens"].to_numpy()
    lr = Pg["log_range"].to_numpy()
    ls = lambda x: -np.logaddexp(0, -x)  # noqa: E731  log sigmoid
    ll_fix = np.logaddexp(dfree - lr + ls(-g_fix), ls(g_fix) - lr)
    Pg = Pg.with_columns(ll_fix=pl.Series(ll_fix))
    s_fix = Pg.group_by("unit").agg(ll_fix=(pl.col("w") * pl.col("ll_fix")).sum())
    U = U.join(s_fix, on="unit")
    for p in POPS:
        x = U.filter(pl.col("pop") == p)
        r_t_cov = spearman_within(x, "t", "cov_w")
        r_t_ex = spearman_within(x, "t", "explained")
        base = summarise_rank(rank_metrics(x, "spec_ll"), mol_of_q)
        fix = summarise_rank(rank_metrics(x, "ll_fix"), mol_of_q)
        ct = x.filter(pl.col("truth")).select("query", "mol", a=pl.col("spec_ll"), b=pl.col("ll_fix"))
        ci = x.filter(~pl.col("truth")).group_by("query").agg(ai=pl.col("spec_ll").mean(), bi=pl.col("ll_fix").mean())
        cc = ct.join(ci, on="query")
        R["Q5"][p] = {"spearman_t_vs_coverage_median": float(np.median(r_t_cov)), "spearman_t_vs_explained_median": float(np.median(r_t_ex)),
                      "frac_queries_negative": float((r_t_cov < 0).mean()),
                      "auc_base": base["auc"], "auc_gate_fixed": fix["auc"], "top1_base": base["top1"], "top1_gate_fixed": fix["top1"],
                      "C_base": float((cc["a"] - cc["ai"]).mean()), "C_gate_fixed": float((cc["b"] - cc["bi"]).mean()),
                      "t_truth_minus_iso_mean": float((x.filter(pl.col("truth")).select("query", "t").join(
                          x.filter(~pl.col("truth")).group_by("query").agg(ti=pl.col("t").mean()), on="query")
                          .select((pl.col("t") - pl.col("ti")).mean())).item())}
    # ---------------- Q6: intensity
    R["Q6"] = {}
    Pw = P.join(pt.select("query", "j", "inten", "irank", "prec"), on=["query", "j"])
    Pw = Pw.with_columns(reached=pl.col("dens").is_finite(),
                         w_unif=1.0 / pl.len().over("unit"),
                         w_lin=pl.col("inten") / pl.col("inten").sum().over("unit"),
                         w_q=pl.col("inten").pow(0.25) / pl.col("inten").pow(0.25).sum().over("unit"))
    sc = Pw.group_by("unit").agg(
        s_unif=(pl.col("w_unif") * pl.col("peak_ll")).sum(), s_lin=(pl.col("w_lin") * pl.col("peak_ll")).sum(),
        s_q=(pl.col("w_q") * pl.col("peak_ll")).sum(), s_cov=(pl.col("w") * pl.col("reached")).sum(),
        s_cov_unif=pl.col("reached").mean(),
        s_dens_reached=(pl.col("w") * pl.when(pl.col("reached")).then(pl.col("dens")).otherwise(0.0)).sum(),
        s_noprec=(pl.col("w") * pl.col("peak_ll") * (~pl.col("prec"))).sum())
    U = U.join(sc, on="unit")
    for p in POPS:
        x = U.filter(pl.col("pop") == p)
        res = {k: summarise_rank(rank_metrics(x, k), mol_of_q) for k in
               ("spec_ll", "s_unif", "s_lin", "s_q", "s_cov", "s_cov_unif", "s_dens_reached", "s_noprec")}
        # truth peaks: predicted share vs observed weight among reached peaks
        y = Pw.filter((pl.col("pop") == p) & pl.col("truth") & pl.col("reached"))
        r = spearman_within(y, "pi", "w", by="unit")
        yy = y.with_columns(pi_n=pl.col("pi") / pl.col("pi").sum().over("unit"), w_n=pl.col("w") / pl.col("w").sum().over("unit"))
        lp, lw = np.log(yy["pi_n"].to_numpy() + 1e-12), np.log(yy["w_n"].to_numpy() + 1e-12)
        slope = float(np.polyfit(lw, lp, 1)[0])
        tot_pi = Pw.filter((pl.col("pop") == p) & pl.col("truth")).group_by("unit").agg(
            pl.col("pi").sum(), (pl.col("w") * pl.col("reached")).sum().alias("covw"))
        # calibration bins of observed normalized weight vs predicted normalized share
        qs = np.quantile(yy["pi_n"].to_numpy(), np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(qs, yy["pi_n"].to_numpy(), side="right") - 1, 0, 9)
        calib = [[float(yy["pi_n"].to_numpy()[b == i].mean()), float(yy["w_n"].to_numpy()[b == i].mean())] for i in range(10)]
        res["truth_reached_spearman_pi_w_median"] = float(np.median(r))
        res["truth_reached_spearman_pi_w_iqr"] = [float(np.quantile(r, .25)), float(np.quantile(r, .75))]
        res["loglog_slope_pi_on_w"] = slope
        res["prior_mass_on_observed_peaks_median"] = float(tot_pi["pi"].median())
        res["weighted_coverage_truth_median"] = float(tot_pi["covw"].median())
        res["calibration_deciles_pi_vs_w"] = calib
        R["Q6"][p] = res
    # ---------------- Q7: fragment program
    pr = np.load(iso / "pairs.npz")
    F = pl.DataFrame({k: pr[k] for k in pr.files}).with_columns(pl.col("unit").cast(pl.Int64))
    F = F.join(units.select("unit", "pop", "spec", "adduct", "domain", "mol"), on="unit")
    F = F.with_columns(obs_n=(pl.col("obs") / pl.col("obs").sum().over("unit")).fill_nan(0.0),
                       size=(pl.col("n_in") / pl.col("mol_atoms")),
                       sizebin=((pl.col("n_in") / pl.col("mol_atoms")) * 5).floor().clip(0, 4).cast(pl.Int8))
    feats = ["cuts", "ring_cut", "arom_cut", "double_cut", "conj_cut", "het_in", "het_out", "sizebin"]
    R["Q7"] = {"calibration": {}, "regression": {}}
    for p in POPS:
        x = F.filter(pl.col("pop") == p)
        tab = {}
        for f in feats:
            g = x.group_by(f).agg(prior=pl.col("prior").sum(), obs=pl.col("obs_n").sum(), n=pl.len()).sort(f)
            S = x["unit"].n_unique()
            tab[f] = {str(int(v)): {"prior_share": float(a / S), "obs_share": float(o / S), "ratio": float(o / max(a, 1e-12)), "n": int(nn)}
                      for v, a, o, nn in g.iter_rows()}
        R["Q7"]["calibration"][p] = tab
        # within-spectrum fixed-effect OLS of log prior per fragment slot on descriptors (sample)
        xs = x.sample(min(x.height, 1_500_000), seed=0)
        cols = {"cuts=2": (xs["cuts"] == 2), "cuts=3": (xs["cuts"] == 3), "cuts=0": (xs["cuts"] == 0),
                "ring_cut": xs["ring_cut"], "arom_cut": xs["arom_cut"], "double_cut": xs["double_cut"], "conj_cut": xs["conj_cut"],
                "het_in": xs["het_in"], "het_out": xs["het_out"], "size_frac": xs["size"],
                "log_mult": np.log(xs["mult"].to_numpy().astype(float)), "frag_N": xs["fN"], "frag_O": xs["fO"],
                "frag_hetero_other": xs["fP"] + xs["fS"] + xs["fX"]}
        X = np.stack([np.asarray(v, float) for v in cols.values()], 1)
        y = xs["logp"].to_numpy().astype(float)
        ok = np.isfinite(y)
        X, y, g = X[ok], y[ok], xs["unit"].to_numpy()[ok]
        _, gi = np.unique(g, return_inverse=True)

        def demean(a):
            s = np.zeros((gi.max() + 1,) + a.shape[1:])
            np.add.at(s, gi, a)
            c = np.bincount(gi)
            return a - (s / (c[:, None] if a.ndim > 1 else c))[gi]
        Xd, yd = demean(X), demean(y)
        beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
        r2 = 1 - ((yd - Xd @ beta) ** 2).sum() / (yd ** 2).sum()
        R["Q7"]["regression"][p] = {"coef": dict(zip(cols, map(float, beta), strict=True)), "within_r2": float(r2),
                                    "sd_logp_within": float(yd.std()), "n": int(len(y))}
    # items: h-shift / water / carrier, observed vs prior
    si = np.load(iso / "spec_items.npz")
    S_u = si["unit"].astype(np.int64)
    pop_of = dict(units.select("unit", "pop").iter_rows())
    add_of = dict(units.select("unit", "adduct").iter_rows())
    prior, obs = si["prior"].astype(np.float64), si["obs"].astype(np.float64)  # (S, 4 cuts, ITEMS)
    obs_n = obs / np.maximum(obs.sum((1, 2), keepdims=True), 1e-12)
    R["Q7"]["items"] = {}
    for p in POPS:
        m = np.array([pop_of[u] == p for u in S_u])
        pi_, ob_ = prior[m].sum(1).mean(0), obs_n[m].sum(1).mean(0)
        out = {}
        for nm, lab in (("h_shift", ITEM_H), ("water", ITEM_W), ("carrier", ITEM_K)):
            out[nm] = {str(int(v)): {"prior": float(pi_[lab == v].sum()), "obs": float(ob_[lab == v].sum())} for v in np.unique(lab)}
        out["by_cuts"] = {str(c): {"prior": float(prior[m][:, c].sum(1).mean()), "obs": float(obs_n[m][:, c].sum(1).mean())} for c in range(4)}
        R["Q7"]["items"][p] = out
    # adducts (Q10): carrier-1 share by adduct, all populations pooled
    R["Q10"] = {}
    adds = np.array([add_of[u] for u in S_u])
    for a in np.unique(adds):
        m = adds == a
        if m.sum() < 20:
            continue
        R["Q10"][a] = {"n": int(m.sum()), "carrier1_prior": float(prior[m][:, :, ITEM_K == 1].sum((1, 2)).mean()),
                       "carrier1_obs": float(obs_n[m][:, :, ITEM_K == 1].sum((1, 2)).mean()),
                       "precursor_like_0cut_prior": float(prior[m][:, 0].sum(1).mean()), "precursor_like_0cut_obs": float(obs_n[m][:, 0].sum(1).mean())}
    # CE response (Q7d): predicted vs observed mean fragment size fraction vs mean CE, per domain, eV-like spectra
    ce = np.load(ROOT / "data/corpus/spectra_store/ce.npy")
    sz = F.group_by("unit").agg(pred=(pl.col("prior") * pl.col("size")).sum() / pl.col("prior").sum(),
                                obs=(pl.col("obs") * pl.col("size")).sum() / pl.col("obs").sum(),
                                pred0=pl.col("prior").filter(pl.col("cuts") == 0).sum(), obs0=pl.col("obs_n").filter(pl.col("cuts") == 0).sum())
    sz = sz.join(units.select("unit", "spec", "pop", "domain"), on="unit")
    cem = np.nanmean(np.where(np.isfinite(ce[sz["spec"].to_numpy()]), ce[sz["spec"].to_numpy()], np.nan), 1)
    sz = sz.with_columns(ce=pl.Series(cem)).filter(pl.col("ce").is_finite() & pl.col("obs").is_finite())
    R["Q7"]["ce"] = {}
    for dom in sorted(sz["domain"].unique().to_list()):
        x = sz.filter((pl.col("domain") == dom) & (pl.col("ce") > 0) & (pl.col("ce") < 150))
        if x.height < 50:
            continue
        cv = x["ce"].to_numpy()
        R["Q7"]["ce"][str(dom)] = {"n": x.height, "slope_pred_per_10": float(np.polyfit(cv, x["pred"].to_numpy(), 1)[0] * 10),
                                    "slope_obs_per_10": float(np.polyfit(cv, x["obs"].to_numpy(), 1)[0] * 10),
                                    "slope_pred0_per_10": float(np.polyfit(cv, x["pred0"].to_numpy(), 1)[0] * 10),
                                    "slope_obs0_per_10": float(np.polyfit(cv, x["obs0"].to_numpy(), 1)[0] * 10),
                                    "corr_pred_obs": float(np.corrcoef(x["pred"].to_numpy(), x["obs"].to_numpy())[0, 1]),
                                    "ce_quantiles": np.quantile(cv, [.1, .5, .9]).tolist()}
    # ---------------- Q9: population shift
    co = np.load(iso / "cond.npz")
    cu = co["unit"].astype(np.int64)
    cv = co["cond"].astype(np.float32)
    popc = np.array([pop_of[u] for u in cu])
    dom_of = dict(units.select("unit", "domain").iter_rows())
    domc = np.array([dom_of[u] for u in cu])
    R["Q9"] = {}
    tr_t = U.filter(pl.col("truth"))
    for p in POPS:
        x = tr_t.filter(pl.col("pop") == p)
        cl = x["mol"].to_numpy()
        R["Q9"][p] = {"t_truth": boot_mean(x["t"].to_numpy(), cl), "explained_truth": boot_mean(x["explained"].to_numpy(), cl),
                      "cov_w_truth": boot_mean(x["cov_w"].to_numpy(), cl),
                      "domains": {str(k): int(v) for k, v in zip(*np.unique(x["domain"].to_numpy(), return_counts=True), strict=True)}}
    # npx vs train timstof (domain 0) conditioning vectors
    def cos(a, b):
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    means = {f"{p}_d{d}": cv[(popc == p) & (domc == d)].mean(0) for p in POPS for d in np.unique(domc) if ((popc == p) & (domc == d)).sum() >= 20}
    R["Q9"]["cond_mean_cosines"] = {f"{a}|{b}": cos(means[a], means[b]) for a in means for b in means if a < b}
    R["Q9"]["cond_within_sd"] = {k: float(cv[(popc == k.split("_d")[0]) & (domc == int(k.split("_d")[1]))].std(0).mean()) for k in means}
    # truth-domain split of the isomer decomposition (timstof train vs npx)
    R["Q1_by_domain"] = {}
    for p in POPS:
        for d in np.unique(q.filter(pl.col("pop") == p)["domain"].to_numpy()):
            x = q.filter((pl.col("pop") == p) & (pl.col("domain") == d))
            if x.height < 30:
                continue
            R["Q1_by_domain"][f"{p}_d{d}"] = {"n": x.height, "f": boot_ratio(x["C"].to_numpy(), x["G"].to_numpy(), x["mol"].to_numpy()),
                                              "mean_G": float(x["G"].mean()), "mean_C": float(x["C"].mean())}
    (OUT / "analysis.json").write_text(json.dumps(R, indent=1, default=float))
    grad_analysis()
    readout_analysis()


def grad_analysis() -> None:
    p = OUT / "grad/grad.json"
    if not p.exists():
        return
    G = json.loads(p.read_text())
    cats, kinds = G["cats"], G["kinds"]
    idx = {(c, k): i * len(kinds) + j for i, c in enumerate(cats) for j, k in enumerate(kinds)}
    out = {"n_spectra_half_truth_iso": G["n_spectra_half_truth_iso"], "groups": {}, "check": G["check"]}
    for g, d in G["groups"].items():
        X = np.array(d["cross"])
        WA, WB = np.array(d["within_A"]), np.array(d["within_B"])

        def ip(a, b, M=X):
            return sum(M[idx[(c1, a)], idx[(c2, b)]] for c1 in cats for c2 in cats)

        tt, ti, ii = ip("t", "t"), ip("t", "i"), ip("i", "i")
        row = {"cross_tt": tt, "cross_ti": ti, "cross_ii": ii, "f_grad": 1 - ti / tt if tt > 0 else None,
               "cos_expected_t_i": ti / math.sqrt(tt * ii) if tt > 0 and ii > 0 else None,
               "signal_to_total_truth": tt / (0.5 * (sum(WA[idx[(c1, 't')], idx[(c2, 't')]] for c1 in cats for c2 in cats)
                                                     + sum(WB[idx[(c1, 't')], idx[(c2, 't')]] for c1 in cats for c2 in cats)))}
        # per category: share of the expected truth step's first-order truth gain and contrast gain
        cat = {}
        for c in cats:
            gt = sum(X[idx[(c, 't')], idx[(c2, 't')]] for c2 in cats)  # <E g_t^c, E g_t>
            gi = sum(X[idx[(c, 'i')], idx[(c2, 't')]] for c2 in cats)  # <E g_i^c, E g_t>
            cat[c] = {"share_truth_gain": gt / tt, "share_isomer_gain": gi / ti if ti else None,
                      "share_contrast_gain": (gt - gi) / (tt - ti) if tt != ti else None}
        row["by_category"] = cat
        out["groups"][g] = row
    mm = {}
    for n, r in G["muon_matrices"].items():
        vals = []
        for key in ("A->B", "B->A"):
            M = np.array(r[key])  # cats x kinds
            vals.append(1 - M[:, 1].sum() / M[:, 0].sum())
        mm[n] = {"group": r["group"], "f_grad_msign": float(np.mean(vals)), "f_grad_msign_halves": vals,
                 "participation_truth": r["A->B_participation_truth_grad"], "participation_contrast": r["A->B_participation_contrast_grad"],
                 "participation_noise": r["participation_half_difference(noise)"]}
    out["muon_matrices"] = mm
    (OUT / "grad_analysis.json").write_text(json.dumps(out, indent=1))


def readout_analysis() -> None:
    d = OUT / "readout"
    if not (d / "summary.json").exists():
        return
    pool = pl.read_parquet(ROOT / "data/eval_v2g/pool.parquet",
                           columns=["qid", "ik14", "formula", "smiles", "generated", "guided", "in_pubchem", "in_library", "in_coconut"])
    R = {}
    for ln, rn in (("C", "g"), ("A2", "mined8x_g")):
        c = pl.read_parquet(d / f"cands_{ln}_{rn}.parquet").join(pool, on=["qid", "ik14"], how="left")
        heavy = c["formula"].map_elements(lambda f: sum(int(n or 1) for e, n in __import__("re").findall(r"([A-Z][a-z]?)(\d*)", f) if e != "H"),
                                          return_dtype=pl.Int64)
        c = c.with_columns(heavy=heavy, a_ll=pl.col("s") - pl.col("disc"))
        tr = c.filter(pl.col("trained"))
        dec = tr.filter(~pl.col("is_true"))
        out = {}
        for score in ("s", "disc", "fwd_ll"):
            for f in ("heavy", "cov_w", "n_reached", "dens_w", "generated", "guided", "in_pubchem", "in_library"):
                x = dec.with_columns(pl.col(f).cast(pl.Float64))
                r = spearman_within(x, score, f, by="qid")
                out[f"spearman_{score}_vs_{f}_decoys"] = {"median": float(np.median(r)) if len(r) else None,
                                                          "mean": float(np.mean(r)) if len(r) else None, "n_queries": int(len(r))}
        # partial (rank-based) correlation within query, decoys: residualise ranks of score and feature on ranks of
        # fwd_ll, cov_w, n_reached
        def partial(df, a, b, ctrl):
            res = []
            for _, g in df.group_by("qid"):
                if g.height < 20:
                    continue
                Z = np.stack([g[x].rank().to_numpy().astype(float) for x in ctrl] + [np.ones(g.height)], 1)
                ya = g[a].rank().to_numpy().astype(float)
                yb = g[b].cast(pl.Float64).rank().to_numpy().astype(float)
                if np.std(yb) == 0:
                    continue
                ra = ya - Z @ np.linalg.lstsq(Z, ya, rcond=None)[0]
                rb = yb - Z @ np.linalg.lstsq(Z, yb, rcond=None)[0]
                if ra.std() > 0 and rb.std() > 0:
                    res.append(np.corrcoef(ra, rb)[0, 1])
            res = np.array(res)
            m = np.random.default_rng(0).choice(res, (500, len(res))).mean(1) if len(res) else None
            return {"median": float(np.median(res)) if len(res) else None, "mean": float(res.mean()) if len(res) else None,
                    "ci90_mean": [float(np.quantile(m, .05)), float(np.quantile(m, .95))] if len(res) else None,
                    "n_queries": int(len(res))} if len(res) else {}
        for f in ("heavy", "generated", "guided", "in_pubchem", "in_library", "n_reached"):
            ctrl = ["fwd_ll", "cov_w"] + (["n_reached"] if f != "n_reached" else [])
            r = partial(dec, "s", f, ctrl)
            if r:
                out[f"partial_s_vs_{f}_given_{'+'.join(ctrl)}"] = r
        # truth vs top-1 under s and fwd_ll: within-query percentile of heavy and n_reached
        def pct(df, col):
            return df.with_columns(pct=(pl.col(col).rank().over("qid") - 1) / (pl.len().over("qid") - 1).clip(1))
        for col in ("heavy", "n_reached", "cov_w"):
            x = pct(tr, col)
            truth = float(x.filter(pl.col("is_true"))["pct"].mean())
            top_s = float(x.sort("s", descending=True).unique("qid", keep="first")["pct"].mean())
            top_l = float(x.sort("fwd_ll", descending=True).unique("qid", keep="first")["pct"].mean())
            out[f"pct_{col}"] = {"truth": truth, "top1_readout": top_s, "top1_fwd_ll": top_l}
        # what the readout reads per peak: vote by descriptor bins
        v = np.load(d / f"votes_{ln}_{rn}.npz")
        V = pl.DataFrame({k: v[k] for k in v.files})
        V = V.filter(pl.col("tanh_d") > -1)  # reached peaks
        out["votes"] = {}
        for f, edges in (("rel_int", [0, .02, .05, .1, .2, .5, 1.01]), ("mz_rel", [0, .2, .4, .6, .8, .95, 1.05, 5]),
                         ("tanh_rel", [-1.01, -.75, -.5, -.25, -.1, -.01, .01]), ("reach", [0, .1, .3, .5, .7, .9, 1.01])):
            b = np.digitize(V[f].to_numpy(), edges) - 1
            out["votes"][f] = [{"bin": [edges[i], edges[i + 1]], "mean_vote": float(V["vote"].to_numpy()[b == i].mean()),
                                "n": int((b == i).sum())} for i in range(len(edges) - 1) if (b == i).sum() > 50]
        X = np.stack([V[k].to_numpy() for k in ("tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "rel_int", "iso")] + [np.ones(V.height)], 1)
        beta, *_ = np.linalg.lstsq(X, V["vote"].to_numpy(), rcond=None)
        yhat = X @ beta
        out["vote_linear_fit"] = {"coef": dict(zip(["tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "rel_int", "iso", "const"],
                                                   map(float, beta), strict=True)),
                                  "r2": float(1 - ((V["vote"].to_numpy() - yhat) ** 2).sum() / ((V["vote"].to_numpy() - V["vote"].mean()) ** 2).sum()),
                                  "feature_sd": {k: float(V[k].std()) for k in ("tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "rel_int", "iso")}}
        R[f"{ln}:{rn}"] = out
    (OUT / "readout_analysis.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
