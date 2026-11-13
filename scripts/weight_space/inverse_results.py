"""Consolidated results JSON of the inverse weight-space study (reads OUT/analysis.json, static.json,
fpfreq.json, probe_*.json; writes OUT/results.json). CPU only, seconds.

    uv run python scripts/weight_space/inverse_results.py
"""

from __future__ import annotations

import json

from inverse_common import LOGGED, OUT


def eff(a, key, arm, metric):
    e = a.get(key, {}).get("effects", {}).get(arm, {}).get(metric)
    return None if e is None else {"delta": round(e["delta"], 4), "ci95": [round(x, 4) for x in e["ci95"]]}


def main():
    a = json.loads((OUT / "analysis.json").read_text())
    st = json.loads((OUT / "static.json").read_text())
    probes = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("probe_*.json"))}
    metrics = ("val_isomer", "val_cross", "val_sum", "val_hard_sum", "val_mixed_cross")
    arms = {}
    for key in sorted(a):
        arms[key] = {arm: {m: eff(a, key, arm, m) for m in metrics} for arm in a[key]["effects"]}
    findings = {
        "F1_timstof_domain_is_e180_identity": {
            "status": "tested (both checkpoints, npx + val, incl. random/zero-row and reverse-swap controls)",
            "collinearity": {"timstof_spectra": 823545, "of_which_enveda180": 822361, "test_spectra_timstof": 1213},
            "domain_rel_update": {ck: st[ck]["groups"]["spec.domain"]["rel_dw"] for ck in ("frag", "mined8x")},
            "npx": {ck: {arm: {m: eff(a, k, arm, m) for m in ("val_isomer", "val_sum", "val_hard_sum")}
                         for k in (f"eval_{ck}_npx", f"eval_{ck}_npx_domctl", f"eval_{ck}_npx_domctl2") if k in a
                         for arm in a[k]["effects"] if arm.startswith("dom_")} for ck in ("frag", "mined8x")},
            "val": {ck: {arm: {m: eff(a, k, arm, m) for m in ("val_isomer", "val_sum")}
                         for k in (f"eval_{ck}", f"eval_{ck}_domctl2") if k in a
                         for arm in a[k]["effects"] if arm.startswith("dom_")} for ck in ("frag", "mined8x")},
        },
        "F3_joint_score_weighting": {
            k: {"combination_weight_mrr": a[k]["combination_weight_mrr"], "paired": a[k]["combination_paired"],
                "within_query_std": a[k]["within_query_std"], "corr_bi_xe": a[k]["within_query_corr_bi_xe"]}
            for k in ("eval_frag", "eval_mined8x", "eval_frag_npx", "eval_mined8x_npx") if k in a},
        "retrieval_scale": {ck: st[ck]["scale"] for ck in ("frag", "mined8x")},
        "mol_geometry": {k: a[k].get("mol_geometry") for k in ("eval_frag", "eval_mined8x")},
        "probe_partA": {name: {k: p.get(k) for k in ("cond_components_norm_mean", "factor_share", "lib_unknown_emb_cos",
                                                    "spec_emb_cov", "probe_r2_spec_emb", "ffn", "layer_norms")}
                        for name, p in probes.items()},
        "probe_partB": {name: {k: p.get(k) for k in ("replica_checks", "cross_attention", "cross_query_part_norm_mean")}
                        for name, p in probes.items() if "replica_checks" in p},
        "dla": {k: a[k]["dla"] for k in a if "dla" in a[k]},
        "dla_condition_margins": (json.loads((OUT / "dla_condition_margins.json").read_text())
                                  if (OUT / "dla_condition_margins.json").exists() else None),
    }
    out = {"logged": LOGGED,
           "reproduction": {k: {"repro_delta": a[k].get("repro_delta"), "n_spectra": a[k]["n_spectra"],
                                "n_structures": a[k]["n_structures"]} for k in a},
           "baseline_metrics": {k: a[k]["metrics"]["baseline"] for k in a},
           "arm_effects": arms, "findings": findings}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
