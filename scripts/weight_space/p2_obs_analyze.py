"""Phase-2 obs: analysis of the activation / Jacobian / ranking-arm outputs (CPU).

Reads phase2/obs/{act_<ckpt>.npz, act_index_<ckpt>.parquet, jac_<ckpt>.npz, rank_<ckpt>_<pop>.npz,
survey_spectra.parquet} and the per-query OOF reciprocal ranks of `data/tmp/lb_diag_20261108/oof_query_rr.parquet`.
Writes analysis_<ckpt>.json.

    CUDA_VISIBLE_DEVICES= uv run python -m scripts.weight_space.p2_obs_analyze --ckpt frag
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
N_F = 64
PERIODS = np.exp(np.linspace(math.log(1e-3), math.log(2000.0), N_F))


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)


def boot_ci(f, groups, n=2000, seed=0):
    """95% CI of statistic f(idx) resampling groups (structures)."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(u))]
    reps = []
    for _ in range(n):
        pick = rng.integers(0, len(u), len(u))
        reps.append(f(np.concatenate([members[k] for k in pick])))
    return [float(np.nanquantile(reps, .025)), float(np.nanquantile(reps, .975))]


def paired(delta, groups, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, delta, len(u)), np.bincount(inv, minlength=len(u))
    draw = rng.integers(0, len(u), (n, len(u)))
    reps = s[draw].sum(1) / c[draw].sum(1)
    return {"delta": float(delta.mean()), "ci95": [float(np.quantile(reps, .025)), float(np.quantile(reps, .975))],
            "n": int(len(delta))}


def shift_metrics(z, idx: pl.DataFrame, cond: str):
    """Per spectrum: Mahalanobis (raw, Ledoit-Wolf), off-subspace energy, max cosine to the reference."""
    pops = idx["pop"].unique(maintain_order=True).to_list()
    raw = {p: z[f"{cond}|{p}|raw"].astype(np.float32) for p in pops}
    ref = np.concatenate([raw[p] for p in pops if p.endswith("|ref")])
    mu = ref.mean(0)
    lw = LedoitWolf().fit(ref - mu)
    P = lw.precision_.astype(np.float32)
    evals, evecs = np.linalg.eigh(np.cov((ref - mu).T))
    evecs = evecs[:, ::-1]
    evals = evals[::-1]
    pr = float(evals.sum() ** 2 / (evals ** 2).sum())
    U64 = evecs[:, :64]
    refu = unit(ref).astype(np.float32)
    out = {}
    for p in pops:
        X = raw[p] - mu
        maha = np.sqrt(np.einsum("ij,jk,ik->i", X, P, X))
        proj = X @ U64
        off = 1 - (proj ** 2).sum(1) / (X ** 2).sum(1).clip(1e-9)
        xu = unit(raw[p]).astype(np.float32)
        nn = np.zeros(len(xu), np.float32)
        for a in range(0, len(xu), 2048):
            S = xu[a:a + 2048] @ refu.T
            if p.endswith("|ref"):
                S[S > 0.99999] = -1  # itself
            nn[a:a + 2048] = S.max(1)
        out[p] = {"maha": maha, "off64": off, "nn_cos": nn, "norm": np.linalg.norm(raw[p], axis=1)}
    return out, {"participation_ratio": pr, "top16_var_share": float(evals[:16].sum() / evals.sum()),
                 "top64_var_share": float(evals[:64].sum() / evals.sum())}


def summarise(metrics, z, cond):
    s = {}
    ctl = np.concatenate([m["maha"] for p, m in metrics.items() if p.endswith("|ctl")])
    ctl_med = float(np.median(ctl))
    for p, m in metrics.items():
        cn = z[f"{cond}|{p}|cond_norm"]
        pn = z[f"{cond}|{p}|peak_norm"]
        s[p] = {"n": int(len(m["maha"])), "maha_median": float(np.median(m["maha"])),
                "maha_rel_ctl": float(np.median(m["maha"]) / ctl_med), "off64_median": float(np.median(m["off64"])),
                "nn_cos_median": float(np.median(m["nn_cos"])), "raw_norm_median": float(np.median(m["norm"])),
                "cond_norm_by_layer": np.median(cn, 0).tolist(), "peak_norm_by_layer": np.median(pn, 0).tolist()}
    return s


def library_probe(z, idx, cond, store_lib, store_dom):
    from casmi.spectra import LIBS
    from casmi.data.domains import DOMAINS
    pops = idx["pop"].unique(maintain_order=True).to_list()
    rows = {p: idx.filter(pl.col("pop") == p)["row"].to_numpy() for p in pops}
    ref = [p for p in pops if p.endswith("|ref")]
    ctl = [p for p in pops if p.endswith("|ctl")]
    X = np.concatenate([unit(z[f"{cond}|{p}|raw"].astype(np.float32)) for p in ref])
    y = np.concatenate([store_lib[rows[p]] for p in ref])
    yd = np.concatenate([store_dom[rows[p]] for p in ref])
    Xc = np.concatenate([unit(z[f"{cond}|{p}|raw"].astype(np.float32)) for p in ctl])
    yc = np.concatenate([store_lib[rows[p]] for p in ctl])
    ydc = np.concatenate([store_dom[rows[p]] for p in ctl])
    res = {}
    for name, yy, yyc, labels in (("lib", y, yc, LIBS), ("domain", yd, ydc, DOMAINS)):
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X, yy)
        pred = clf.predict(Xc)
        classes = np.unique(yyc)
        bal = float(np.mean([(pred[yyc == c] == c).mean() for c in classes]))
        r = {"ctl_balanced_acc": bal, "chance": 1 / len(classes), "classes": [labels[c] for c in clf.classes_]}
        for p in pops:
            if p.endswith("|ref") or p.endswith("|ctl"):
                continue
            pr = clf.predict(unit(z[f"{cond}|{p}|raw"].astype(np.float32)))
            u, c = np.unique(pr, return_counts=True)
            r[p] = {labels[k]: float(v / len(pr)) for k, v in zip(u, c)}
        res[name] = r
    return res


def jacobian_summary(ckpt):
    j = np.load(OUT / f"jac_{ckpt}.npz", allow_pickle=True)
    names = list(j["names"])
    groups = sorted({k.split("|")[0] for k in j.files if "|" in k})
    fine, nominal = PERIODS < 0.1, (PERIODS >= 0.1) & (PERIODS < 3)
    mid, coarse = (PERIODS >= 3) & (PERIODS < 100), PERIODS >= 100
    out = {}
    for g in groups:
        J, G = j[f"{g}|J"], j[f"{g}|G"]
        Gs = G / G.sum(1, keepdims=True)
        mJ, mG = J.mean(0), Gs.mean(0)
        sel = lambda pre, m: [names.index(f"{pre}{k}") for k in np.flatnonzero(m)]  # noqa: E731
        agg = {}
        for pre in ("mz", "loss", "prec"):
            for bn, m in (("fine", fine), ("nominal", nominal), ("mid", mid), ("coarse", coarse), ("lt5mDa", PERIODS < .005),
                          ("lt20mDa", PERIODS < .02)):
                agg[f"{pre}_{bn}"] = float(mG[sel(pre, m)].sum())
        for nm in ("sqrt_int", "log_int", "ce_has", "ce_mean", "ce_spread", "prec_scalar", "adduct", "domain", "lib"):
            agg[nm] = float(mG[names.index(nm)])
        out[g] = {"share": agg, "J_band_mz": mJ[[names.index(f"mz{k}") for k in range(N_F)]].tolist(),
                  "J_band_loss": mJ[[names.index(f"loss{k}") for k in range(N_F)]].tolist(),
                  "G_band_mz": mG[[names.index(f"mz{k}") for k in range(N_F)]].tolist(),
                  "G_band_loss": mG[[names.index(f"loss{k}") for k in range(N_F)]].tolist(),
                  "J": {nm: float(mJ[names.index(nm)]) for nm in ("sqrt_int", "log_int", "ce_has", "ce_mean", "ce_spread",
                                                                  "prec_scalar", "adduct", "domain", "lib")},
                  "n": int(len(J))}
    return out


def failure(metrics, idx, ckpt, survey):
    """Does shift predict per-spectrum within-formula RR (npx, val)?"""
    from casmi.spectra import LIB_INDEX, SpectrumStore
    store = SpectrumStore()
    res = {}
    for pop, popname in (("npx", "npx"), ("val", "val")):
        f = OUT / f"rank_{ckpt}_{pop}.npz"
        if not f.exists():
            continue
        r = np.load(f)
        specs, mol = r["specs"], r["spec_mol"]
        rows = idx.filter(pl.col("pop") == popname)["row"].to_numpy()
        pos = {int(s): k for k, s in enumerate(rows)}
        keep = np.array([int(s) in pos for s in specs])
        k = np.array([pos[int(s)] for s in specs[keep]])
        sv = survey.filter(pl.col("pop") == popname).select("row", "n", "entropy", "ce_mean", "prec")
        sv = dict(zip(sv["row"].to_list(), sv.select("n", "entropy", "ce_mean", "prec").rows()))
        ncand = np.bincount(r["cand_spec"][np.isin(r["cand_src"], (0, 1))], minlength=len(specs))
        lib = np.asarray(store.lib_id)[specs[keep]]
        for score in ("sum", "isomer", "cross"):
            rr = r[f"baseline|val|{score}"][keep]
            for mname in ("maha", "nn_cos", "off64"):
                x = metrics[popname][mname][k]
                rho = spearmanr(x, rr).statistic
                ci = boot_ci(lambda ii: spearmanr(x[ii], rr[ii]).statistic, mol[keep], n=500)
                # partial: residualise ranks on n peaks, precursor, number of candidates
                cov = np.column_stack([np.array([sv[int(s)][0] for s in specs[keep]]), np.array([sv[int(s)][3] for s in specs[keep]]),
                                       ncand[keep]])
                rk = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731
                C = np.column_stack([np.ones(len(rr))] + [rk(c) for c in cov.T])
                res_x = rk(x) - C @ np.linalg.lstsq(C, rk(x), rcond=None)[0]
                res_y = rk(rr) - C @ np.linalg.lstsq(C, rk(rr), rcond=None)[0]
                part = float(np.corrcoef(res_x, res_y)[0, 1])
                res[f"{pop}|{score}|{mname}"] = {"spearman": float(rho), "ci95": ci, "partial_rank_corr": part,
                                                 "n": int(len(rr))}
                if pop == "val":
                    for sub, msk in (("e180", lib == LIB_INDEX["enveda-180"]), ("other", lib != LIB_INDEX["enveda-180"])):
                        res[f"{pop}|{score}|{mname}|{sub}"] = {"spearman": float(spearmanr(x[msk], rr[msk]).statistic),
                                                               "n": int(msk.sum())}
            # quintiles of nn_cos -> mean RR
            x = metrics[popname]["nn_cos"][k]
            q = np.quantile(x, [0, .2, .4, .6, .8, 1])
            b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 4)
            res[f"{pop}|{score}|nn_cos_quintile_rr"] = [float(rr[b == i].mean()) for i in range(5)]
    return res


def query_failure(metrics, idx):
    """Query-level: mean shift of a pool query's spectra vs its OOF RR (A3 system)."""
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
    rr = pl.read_parquet(ROOT / "data/tmp/lb_diag_20261108/oof_query_rr.parquet").select("qid", "pool", "cls", "A3", "P6full")
    out = {}
    for pool in ("np", "e180", "pub"):
        p = f"pool|{pool}"
        rows = idx.filter(pl.col("pop") == p)["row"].to_numpy()
        pos = {int(s): k for k, s in enumerate(rows)}
        qq = q.filter(pl.col("pool") == pool).join(rr.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid", how="inner")
        for mname in ("maha", "nn_cos"):
            v = metrics[p][mname]
            mean_shift = np.array([np.mean([v[pos[int(s)]] for s in sp if int(s) in pos]) if any(int(s) in pos for s in sp)
                                   else np.nan for sp in qq["spectra"].to_list()])
            ok = np.isfinite(mean_shift)
            rk = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731
            # controls: structural novelty (max Tanimoto to training) and the query's number of spectra
            C = np.column_stack([np.ones(int(ok.sum())), rk(qq["maxsim_train"].to_numpy()[ok]),
                                 rk(qq["spectra"].list.len().to_numpy()[ok])])
            for sysname in ("A3", "P6full"):
                y = qq[sysname].to_numpy()[ok]
                rx = rk(mean_shift[ok]) - C @ np.linalg.lstsq(C, rk(mean_shift[ok]), rcond=None)[0]
                ry = rk(y) - C @ np.linalg.lstsq(C, rk(y), rcond=None)[0]
                out[f"{pool}|{mname}|{sysname}"] = {"spearman": float(spearmanr(mean_shift[ok], y).statistic),
                                                    "partial_rank_corr_maxsim_nspec": float(np.corrcoef(rx, ry)[0, 1]),
                                                    "n": int(ok.sum())}
            for cls in ("C1", "C2", "C3"):
                m = ok & (qq["cls"].to_numpy() == cls)
                if m.sum() > 20:
                    out[f"{pool}|{mname}|A3|{cls}"] = {"spearman": float(spearmanr(mean_shift[m], qq["A3"].to_numpy()[m]).statistic),
                                                       "n": int(m.sum())}
    return out


def drivers(metrics, idx, survey):
    """Which spectrum properties go with shift, over the test-like and training-control populations."""
    out = {}
    feats = ["n", "entropy", "frac_lt1pct", "base_is_prec", "above_prec", "n_ce", "ce_mean", "prec", "min_int"]
    for p in ("npx", "pool|pub", "pool|e180", "val"):
        sv = survey.filter(pl.col("pop") == p)
        rows = idx.filter(pl.col("pop") == p)["row"].to_numpy()
        sv = sv.join(pl.DataFrame({"row": rows, "k": np.arange(len(rows))}), on="row")
        k = sv["k"].to_numpy()
        for mname in ("maha", "nn_cos"):
            y = metrics[p][mname][k]
            out[f"{p}|{mname}"] = {f: float(spearmanr(sv[f].cast(pl.Float64).to_numpy(), y, nan_policy="omit").statistic)
                                   for f in feats}
            ad = sv["adduct"].to_numpy()
            out[f"{p}|{mname}|by_adduct"] = {a: float(np.median(y[ad == a])) for a in np.unique(ad) if (ad == a).sum() >= 20}
    return out


def rank_arms(ckpt):
    from casmi.spectra import LIB_INDEX, SpectrumStore
    lib = np.asarray(SpectrumStore().lib_id)
    out = {}
    for pop in ("val", "npx"):
        f = OUT / f"rank_{ckpt}_{pop}.npz"
        if not f.exists():
            continue
        r = np.load(f)
        arms = sorted({k.split("|")[0] for k in r.files if k.count("|") == 2})
        l = lib[r["specs"]]
        subsets = {"all": np.ones(len(l), bool)} if pop == "npx" else {
            "e180": l == LIB_INDEX["enveda-180"], "other": l != LIB_INDEX["enveda-180"], "all": np.ones(len(l), bool)}
        for sname, m in subsets.items():
            for kind in ("sum", "isomer", "cross"):
                for cset in ("val", "val_hard"):
                    base = r[f"baseline|{cset}|{kind}"]
                    out[f"{pop}|{sname}|{cset}|{kind}|baseline_mrr"] = float(base[m].mean())
                    for a in arms:
                        if a == "baseline":
                            continue
                        out[f"{pop}|{sname}|{cset}|{kind}|{a}"] = paired((r[f"{a}|{cset}|{kind}"] - base)[m], r["spec_mol"][m])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rank-only", action="store_true", help="only the ranking-arm deltas -> rank_arms_<ckpt>.json")
    args = ap.parse_args()
    if args.rank_only:
        (OUT / f"rank_arms_{args.ckpt}.json").write_text(json.dumps(rank_arms(args.ckpt), indent=1))
        return
    from casmi.spectra import SpectrumStore
    store = SpectrumStore()
    z = np.load(OUT / f"act_{args.ckpt}.npz")
    idx = pl.read_parquet(OUT / f"act_index_{args.ckpt}.parquet")
    survey = pl.read_parquet(OUT / "survey_spectra.parquet")
    res = {}
    mets = {}
    for cond in ("native", "unk"):
        m, glob = shift_metrics(z, idx, cond)
        mets[cond] = m
        res[f"shift_{cond}"] = summarise(m, z, cond) | {"_reference": glob}
        print(cond, json.dumps({p: {k: round(v, 3) for k, v in s.items() if isinstance(v, float)}
                                for p, s in res[f"shift_{cond}"].items() if not p.startswith("train") and p != "_reference"}), flush=True)
    res["library_probe_unk"] = library_probe(z, idx, "unk", np.asarray(store.lib_id), np.asarray(store.domain_id))
    print(json.dumps(res["library_probe_unk"], indent=0)[:3000], flush=True)
    res["jacobian"] = jacobian_summary(args.ckpt)
    res["drivers_native"] = drivers(mets["native"], idx, survey)
    res["failure_native"] = failure(mets["native"], idx, args.ckpt, survey)
    res["failure_unk"] = failure(mets["unk"], idx, args.ckpt, survey)
    res["query_failure_native"] = query_failure(mets["native"], idx)
    res["rank_arms"] = rank_arms(args.ckpt)
    np.savez_compressed(OUT / f"shift_{args.ckpt}.npz", **{f"{c}|{p}|{k}": v for c, m in mets.items() for p, d in m.items()
                                                          for k, v in d.items()})
    (OUT / f"analysis_{args.ckpt}.json").write_text(json.dumps(res, indent=1))
    for k in ("jacobian", "failure_native", "query_failure_native", "drivers_native"):
        print(k, json.dumps(res[k])[:2500], flush=True)


if __name__ == "__main__":
    main()
