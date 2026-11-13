"""CPU analysis of inverse_eval / inverse_probe outputs: paired cluster bootstrap of arm effects, per-library
breakdown, retrieval/cross combination weight, embedding geometry, direct-logit-attribution summaries.

    uv run python scripts/weight_space/inverse_analyze.py
"""

from __future__ import annotations

import json

import numpy as np

from inverse_common import OUT

OWNER, DECOY, FOREIGN, HARD = 0, 1, 2, 3
SETS = {"val": (OWNER, DECOY), "val_hard": (OWNER, DECOY, HARD), "val_mixed": (OWNER, DECOY, FOREIGN)}
B = 2000


def cluster_boot(delta: np.ndarray, cluster: np.ndarray, rng) -> tuple[float, float, float]:
    """Mean of per-spectrum deltas and its 95 % CI, resampling structures (clusters) with replacement."""
    u, inv = np.unique(cluster, return_inverse=True)
    s = np.bincount(inv, weights=delta, minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    idx = rng.integers(0, len(u), size=(B, len(u)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return float(delta.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def rr_of(score, cand_spec, first, is_true, among):
    S = len(first)
    true = score[first]
    other = ~is_true & among
    above = np.bincount(cand_spec, weights=((score > true[cand_spec]) & other), minlength=S)
    tied = np.bincount(cand_spec, weights=((score == true[cand_spec]) & other), minlength=S)
    return 1 / (1 + above + 0.5 * tied)


def analyze_eval(path, rng):
    z = np.load(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    arms = list(meta["arms"])
    mol = z["spec_mol"]
    out = {"n_spectra": int(meta["n_spectra"]), "n_structures": int(meta["n_structures"]), "metrics": meta["arms"],
           "repro_delta": meta.get("repro_delta"), "effects": {}}
    for arm in arms:
        if arm == "baseline":
            continue
        eff = {}
        for prefix in SETS:
            for kind in ("isomer", "cross", "sum"):
                d = z[f"{arm}|{prefix}|{kind}"] - z[f"baseline|{prefix}|{kind}"]
                m, lo, hi = cluster_boot(d, mol, rng)
                eff[f"{prefix}_{kind}"] = {"delta": m, "ci95": [lo, hi], "frac_changed": float((d != 0).mean())}
        out["effects"][arm] = eff
    # combination weight lambda: bi + lambda * xe
    cand_spec, cand_src = z["cand_spec"], z["cand_src"]
    first = np.r_[0, np.cumsum(np.bincount(cand_spec))[:-1]]
    is_true = cand_src == OWNER
    lam = {}
    for prefix, srcs in SETS.items():
        among = np.isin(cand_src, srcs)
        lam[prefix] = {str(l): float(rr_of(z["bi"] + l * z["xe"], cand_spec, first, is_true, among).mean())
                       for l in (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 8)}
        lam[prefix]["cross_only"] = float(rr_of(z["xe"], cand_spec, first, is_true, among).mean())
    out["combination_weight_mrr"] = lam
    paired = {}
    for prefix, srcs in SETS.items():
        among = np.isin(cand_src, srcs)
        base = rr_of(z["bi"] + z["xe"], cand_spec, first, is_true, among)
        for name, sc in (("cross_only", z["xe"]), ("lambda4", z["bi"] + 4 * z["xe"]), ("retrieval_only", z["bi"])):
            m, lo, hi = cluster_boot(rr_of(sc, cand_spec, first, is_true, among) - base, mol, rng)
            paired[f"{prefix}:{name}_minus_sum"] = {"delta": m, "ci95": [lo, hi]}
    out["combination_paired"] = paired
    # score scales on same-formula sets: within-query std of each score
    among = np.isin(cand_src, SETS["val"])
    def within_std(s):
        mu = np.bincount(cand_spec[among], weights=s[among]) / np.bincount(cand_spec[among])
        return float(np.sqrt(np.mean((s[among] - mu[cand_spec[among]]) ** 2)))
    out["within_query_std"] = {"bi": within_std(z["bi"]), "xe": within_std(z["xe"])}
    corr = []
    for k in np.unique(cand_spec)[:4000]:
        sel = (cand_spec == k) & among
        if sel.sum() > 3:
            corr.append(np.corrcoef(z["bi"][sel], z["xe"][sel])[0, 1])
    out["within_query_corr_bi_xe"] = float(np.nanmean(corr))
    # embedding geometry (unit vectors): within-formula spread of decoys vs global spread
    if "mol_sum_decoy" in z:
        cnt = z["mol_cnt_decoy"]
        ok = cnt >= 2
        mbar = z["mol_sum_decoy"][ok] / cnt[ok, None]
        within = 1 - (mbar ** 2).sum(1)  # E||m - mean||^2 within a query (unit vectors), biased by 1/n
        within *= cnt[ok] / (cnt[ok] - 1)
        allm = z["mol_sum_decoy"][ok].sum(0) / cnt[ok].sum()
        owner = z["mol_sum_owner"][ok]
        spec = z["spec_emb"][ok]
        rng2 = np.random.default_rng(1)
        perm = rng2.permutation(len(owner))
        out["mol_geometry"] = {
            "within_formula_spread": float(within.mean()), "global_spread": float(1 - (allm ** 2).sum()),
            "within_share": float(within.mean() / (1 - (allm ** 2).sum())),
            "cos_owner_to_own_decoy_mean": float((owner * mbar).sum(1).mean() / np.sqrt((mbar ** 2).sum(1)).mean()),
            "cos_spec_owner": float((spec * owner).sum(1).mean()),
            "cos_spec_owndecoys_mean": float((spec * mbar).sum(1).mean()),
            "cos_spec_other_owner": float((spec * owner[perm]).sum(1).mean()),
        }
        # per-library breakdown
    return out, z


def per_library(z, spectra_lib, arms):
    out = {}
    lib = spectra_lib[z["specs"]]
    for arm in arms:
        r = {}
        for prefix in ("val", "val_hard"):
            for kind in ("isomer", "cross", "sum"):
                v = z[f"{arm}|{prefix}|{kind}"]
                r[f"{prefix}_{kind}"] = {int(l): [float(v[lib == l].mean()), int((lib == l).sum())] for l in np.unique(lib)}
        out[arm] = r
    return out


def dla_summary(dla_path, z):
    d = np.load(dla_path)
    dest = d["dest"]
    cand_spec, cand_src = z["cand_spec"], z["cand_src"]
    nC = np.bincount(cand_spec)
    seen = np.bincount(cand_spec[dest], minlength=len(nC))
    complete = seen == nC
    keys = [k for k in d.files if k[:2] in ("S:", "M:", "X:")]
    full = {k: np.full(len(cand_spec), np.nan) for k in keys + ["bi", "xe"]}
    for k in full:
        full[k][dest] = d[k]
    agree = float(np.nanmax(np.abs(full["bi"][dest] - z["bi"][dest])))
    out = {"n_spectra_complete": int(complete.sum()), "bi_agreement_maxabs_vs_eval": agree,
           "xe_agreement_maxabs_vs_eval": float(np.nanmax(np.abs(full["xe"][dest] - z["xe"][dest])))}
    first = np.r_[0, np.cumsum(nC)[:-1]]
    for setname, src in (("decoy", DECOY), ("hard", HARD), ("foreign", FOREIGN)):
        sel = complete[cand_spec] & (cand_src == src)
        if not sel.any():
            continue
        ks = np.unique(cand_spec[sel])
        res = {}
        for fam, total in (("S:", "bi"), ("M:", "bi"), ("X:", "xe")):
            tot_owner = full[total][first[ks]]
            tot_mean = np.bincount(cand_spec[sel], weights=full[total][sel], minlength=len(nC))[ks] / np.bincount(cand_spec[sel], minlength=len(nC))[ks]
            # within-query variance share: cov(component, total) / var(total), over candidates of the set + owner
            comp = {}
            for k in keys:
                if not k.startswith(fam):
                    continue
                c_owner = full[k][first[ks]]
                c_mean = np.bincount(cand_spec[sel], weights=full[k][sel], minlength=len(nC))[ks] / np.bincount(cand_spec[sel], minlength=len(nC))[ks]
                cv = full[k][sel] - (np.bincount(cand_spec[sel], weights=full[k][sel], minlength=len(nC)) / np.maximum(1, np.bincount(cand_spec[sel], minlength=len(nC))))[cand_spec[sel]]
                tv = full[total][sel] - (np.bincount(cand_spec[sel], weights=full[total][sel], minlength=len(nC)) / np.maximum(1, np.bincount(cand_spec[sel], minlength=len(nC))))[cand_spec[sel]]
                comp[k[2:]] = {"margin_owner_minus_mean": float((c_owner - c_mean).mean()),
                               "var_share": float((cv * tv).sum() / (tv * tv).sum()),
                               "abs_mean": float(np.abs(full[k][sel]).mean())}
            res[fam[0]] = {"total_margin": float((tot_owner - tot_mean).mean()), "components": comp}
        out[setname] = res
    return out


def main():
    rng = np.random.default_rng(0)
    from casmi.spectra import SpectrumStore
    lib = np.asarray(SpectrumStore().lib_id)
    report = {}
    for path in sorted(OUT.glob("eval_*.npz")):
        name = path.stem
        r, z = analyze_eval(path, rng)
        r["per_library"] = per_library(z, lib, list(r["metrics"]))
        ck = name.split("_")[1]
        dla = OUT / f"dla_{ck}{'_npx' if '_npx' in name else ''}.npz"
        if dla.exists() and "bi" in z:
            r["dla"] = dla_summary(dla, z)
        report[name] = r
        print(name, json.dumps({a: {k: round(v["delta"], 4) for k, v in e.items() if k.endswith(("isomer", "cross", "sum"))}
                                for a, e in r["effects"].items()}, indent=None)[:3000])
    (OUT / "analysis.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
