"""Live `v10-Native` head-to-head, drift forensics, and diversity ensemble replay for `SpecUni v28-ScratchHead1-Physics`.

Splices `v28_scratch_v26_sev2_pf3` live `v10-Native` (`SpecEmbed-v2` 406k + `PF3 0.70`) per-model tapes
with cached bit-identical-slate tapes from:
  - `data/tmp/specuni_v27_physics12k_sev2_20261202/live_v10_h2h/{h1,np500}` (`v26_physics_sev2_pf3`)
  - `data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/{h1,np500}` (`v21_zeroce_peakduel_sev2_pf3`, `data10x_v1_sev2_pf3`)
  - `data/tmp/specuni_stage2b_sev2_all4_20261202/{live_h1_sg/h1,live_np500/np500,live_sg/swapguard}` (`v7_arch_sev2_pf3`, `v25_freshtrunk_sev2_pf3`, `data10x_v3_sev2_pf3`, `v23_scale384_sev2_pf3`)

Strict compliance: ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[2]
_REPO_ROOT = (
    _HERE
    if (_HERE / "data/library").exists()
    else (_HERE.parents[1] if len(_HERE.parents) > 1 and (_HERE.parents[1] / "data/library").exists() else _HERE)
)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    load_h1_panel,
    load_np500_panel,
)
from casmi.v8_unify.replay import paired_family_bootstrap as paired_family_bootstrap_v8  # noqa: E402
from scripts.specuni.analyze_v27_live import (  # noqa: E402
    _drift_forensics,
    _load_per_model,
    _score_live_arm,
)


def _live_corr(slate: pl.DataFrame, a: np.ndarray, b: np.ndarray) -> dict:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    m = np.isfinite(a64) & np.isfinite(b64)
    r_glob = float(np.corrcoef(a64[m], b64[m])[0, 1]) if m.sum() > 2 else float("nan")
    df = pl.DataFrame({"qid": slate["qid"].to_numpy()[m], "a": a64[m], "b": b64[m]}).with_columns(
        (pl.col("a") - pl.col("a").mean().over("qid")).alias("ac"),
        (pl.col("b") - pl.col("b").mean().over("qid")).alias("bc"),
    )
    ac = df["ac"].to_numpy()
    bc = df["bc"].to_numpy()
    r_wq = float(np.corrcoef(ac, bc)[0, 1]) if (np.std(ac) > 1e-12 and np.std(bc) > 1e-12) else float("nan")
    return {"global_r": round(r_glob, 5), "within_query_r": round(r_wq, 5), "n": int(m.sum())}


def _assert_same_slate(s_ref: pl.DataFrame, s_other: pl.DataFrame, label: str) -> None:
    if s_ref.height != s_other.height:
        raise ValueError(f"Slate height mismatch ({label}): {s_ref.height} vs {s_other.height}")
    if not np.array_equal(s_ref["qid"].to_numpy(), s_other["qid"].to_numpy()):
        raise ValueError(f"Slate qid order mismatch ({label})")
    mk = "metric_key" if "metric_key" in s_ref.columns else "ik14"
    if s_ref[mk].to_list() != s_other[mk].to_list():
        raise ValueError(f"Slate {mk} mismatch ({label})")


def _eval_swapguard_blend(sg_dir: Path, all4_sg_dir: Path, arms: dict[str, list[str]]) -> dict:
    """Evaluate SwapGuard (NP500-k64 right/perm/rho) by splicing v28 with cached all4 per-model tapes."""
    p_v28 = sg_dir / "per_model.npz"
    if not p_v28.is_file():
        return {}
    df_r = pl.read_parquet(sg_dir / "right_scores.parquet")
    df_p = pl.read_parquet(sg_dir / "perm_scores.parquet")

    z_v28 = np.load(p_v28, allow_pickle=False)
    pm_r: dict[str, np.ndarray] = {}
    pm_p: dict[str, np.ndarray] = {}
    for i, nm in enumerate([str(x) for x in z_v28["ckpt_names"].tolist()]):
        pm_r[nm] = z_v28[f"m{i}__right"].astype(np.float32)
        pm_p[nm] = z_v28[f"m{i}__perm"].astype(np.float32)

    p_all4 = all4_sg_dir / "per_model.npz"
    if p_all4.is_file():
        z_a4 = np.load(p_all4, allow_pickle=False)
        for i, nm in enumerate([str(x) for x in z_a4["ckpt_names"].tolist()]):
            if nm not in pm_r and len(z_a4[f"m{i}__right"]) == df_r.height:
                pm_r[nm] = z_a4[f"m{i}__right"].astype(np.float32)
                pm_p[nm] = z_a4[f"m{i}__perm"].astype(np.float32)

    out: dict = {}
    n_q = int(df_r["bag_id"].n_unique())
    for aname, keys in arms.items():
        if not all(k in pm_r for k in keys):
            continue
        sr = np.mean([pm_r[k] for k in keys], axis=0)
        sp = np.mean([pm_p[k] for k in keys], axis=0)
        dr = df_r.with_columns(pl.Series("_s", sr))
        dp = df_p.with_columns(pl.Series("_s", sp))
        m_r = mrr25_denom(dr, "bag_id", "is_true", "_s", n_q)
        m_p = mrr25_denom(dp, "bag_id", "is_true", "_s", n_q)
        rhos = []
        for _bid, g in dr.select("bag_id", pl.col("_s").alias("r")).with_columns(pl.Series("p", sp)).group_by("bag_id"):
            if g.height >= 3:
                rv = spearmanr(g["r"].to_numpy(), g["p"].to_numpy()).statistic
                if np.isfinite(rv):
                    rhos.append(float(rv))
        med_rho = float(np.median(rhos)) if rhos else float("nan")
        out[aname] = {
            "right": round(m_r, 5),
            "perm": round(m_p, 5),
            "median_rho": round(med_rho, 5),
            "gate_pass": bool(m_p <= 0.110 and med_rho <= 0.250),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Analyze live v10-Native results for SpecUni v28-ScratchHead1-Physics")
    ap.add_argument("--v28-live-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v28_scratch_20261203/live_v10")
    ap.add_argument("--v27-live-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v27_physics12k_sev2_20261202/live_v10_h2h")
    ap.add_argument("--sev2-406k-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h")
    ap.add_argument("--sev2-all4-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_stage2b_sev2_all4_20261202")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v28_scratch_20261203/live_v10_analysis.json")
    args = ap.parse_args(argv)

    h1_owners = load_h1_panel(_REPO_ROOT / "data").owners
    np_owners = load_np500_panel(_REPO_ROOT / "data").owners

    arms: dict[str, list[str]] = {
        "solo_v28_sev2": ["v28_scratch_v26_sev2_pf3"],
        "solo_v26_sev2": ["v26_physics_sev2_pf3"],
        "solo_v21_sev2": ["v21_zeroce_peakduel_sev2_pf3"],
        "solo_d10x1_sev2": ["data10x_v1_sev2_pf3"],
        "solo_v7_sev2": ["v7_arch_sev2_pf3"],
        "solo_v25_sev2": ["v25_freshtrunk_sev2_pf3"],
        "pair_v28_v26": ["v28_scratch_v26_sev2_pf3", "v26_physics_sev2_pf3"],
        "pair_v28_d10x1": ["v28_scratch_v26_sev2_pf3", "data10x_v1_sev2_pf3"],
        "pair_v28_v7": ["v28_scratch_v26_sev2_pf3", "v7_arch_sev2_pf3"],
        "pair_v26_d10x1": ["v26_physics_sev2_pf3", "data10x_v1_sev2_pf3"],
        "pair_v21_d10x1": ["v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3"],
        "tri_v28_v26_d10x1": ["v28_scratch_v26_sev2_pf3", "v26_physics_sev2_pf3", "data10x_v1_sev2_pf3"],
        "tri_v28_v26_v7": ["v28_scratch_v26_sev2_pf3", "v26_physics_sev2_pf3", "v7_arch_sev2_pf3"],
        "tri_v26_v21_d10x1": ["v26_physics_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3"],
        "quad_v28_v26_d10x1_v7": ["v28_scratch_v26_sev2_pf3", "v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v7_arch_sev2_pf3"],
        "quad_v26_v21_d10x1_v7": ["v26_physics_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3", "v7_arch_sev2_pf3"],
        "quint_v28_v26_v21_d10x1_v7": [
            "v28_scratch_v26_sev2_pf3",
            "v26_physics_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
        ],
        "sev2_5m_v25": [
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "v23_scale384_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
        ],
        "sev2_5m_v28_v26_d10x1_d10x3_v7": [
            "v28_scratch_v26_sev2_pf3",
            "v26_physics_sev2_pf3",
            "data10x_v1_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v7_arch_sev2_pf3",
        ],
        "sev2_5m_v25_plus_v28": [
            "v28_scratch_v26_sev2_pf3",
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "v23_scale384_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
        ],
        "sev2_5m_v28_v26_d10x1_v25_v7": [
            "v28_scratch_v26_sev2_pf3",
            "v26_physics_sev2_pf3",
            "data10x_v1_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
            "v7_arch_sev2_pf3",
        ],
        "sev2_6m_plus_v28_v26": [
            "v28_scratch_v26_sev2_pf3",
            "v26_physics_sev2_pf3",
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
        ],
    }

    report: dict = {"panels": {}, "swapguard": {}}
    panel_specs = (
        ("h1", h1_owners, args.sev2_all4_dir / "live_h1_sg/h1"),
        ("np500", np_owners, args.sev2_all4_dir / "live_np500/np500"),
    )

    for pname, owners, all4_pdir in panel_specs:
        pdir_v28 = args.v28_live_dir / pname
        if not (pdir_v28 / "per_model.npz").is_file():
            continue
        slate = pl.read_parquet(pdir_v28 / "scored_slate.parquet")
        pm = _load_per_model(pdir_v28 / "per_model.npz")

        for src_label, src_dir in (
            ("v27", args.v27_live_dir / pname),
            ("sev2_406k", args.sev2_406k_dir / pname),
            ("sev2_all4", all4_pdir),
        ):
            if (src_dir / "per_model.npz").is_file() and (src_dir / "scored_slate.parquet").is_file():
                s_other = pl.read_parquet(src_dir / "scored_slate.parquet")
                _assert_same_slate(slate, s_other, f"{pname}:{src_label}")
                for k, v in _load_per_model(src_dir / "per_model.npz").items():
                    if k not in pm:
                        pm[k] = v

        # Drift forensics + pairwise live correlations
        drift: dict = {}
        for k in ("v28_scratch_v26_sev2_pf3", "v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v7_arch_sev2_pf3"):
            if k in pm:
                drift[k] = _drift_forensics(slate, owners, pm[k]["rag"], pm[k]["norag"], pm[k]["p_absent"])

        corrs: dict = {}
        if "v28_scratch_v26_sev2_pf3" in pm:
            for rk in ("v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3", "v7_arch_sev2_pf3"):
                if rk in pm:
                    corrs[f"v28_vs_{rk}"] = {
                        fld: _live_corr(slate, pm["v28_scratch_v26_sev2_pf3"][fld], pm[rk][fld])
                        for fld in ("fwd", "norag", "rag")
                    }

        arm_res: dict = {}
        per_q_def: dict[str, np.ndarray] = {}
        fams = owners["truth_key"].to_numpy()
        for aname, keys in arms.items():
            if not all(k in pm for k in keys):
                continue
            r_def, rr_def = _score_live_arm(slate, owners, pm, keys, workers=4, use_norag=False)
            r_nr, _ = _score_live_arm(slate, owners, pm, keys, workers=4, use_norag=True)
            r_c5, _ = _score_live_arm(slate, owners, pm, keys, workers=4, rag_delta_cap=5.0, use_norag=False)
            arm_res[aname] = {
                "def_mrr25": r_def["mrr25"],
                "def_t1": r_def["top1"],
                "cap5_mrr25": r_c5["mrr25"],
                "norag_mrr25": r_nr["mrr25"],
                "rag_lift": round(r_def["mrr25"] - r_nr["mrr25"], 5),
                "models": keys,
            }
            per_q_def[aname] = rr_def

        boots: dict = {}
        for label, a_k, b_k in (
            ("solo_v28_vs_v26", "solo_v28_sev2", "solo_v26_sev2"),
            ("pair_v28_v26_vs_v26", "pair_v28_v26", "solo_v26_sev2"),
            ("tri_v28_v26_d10x1_vs_pair_v26_d10x1", "tri_v28_v26_d10x1", "pair_v26_d10x1"),
            ("tri_v28_v26_d10x1_vs_tri_v26_v21_d10x1", "tri_v28_v26_d10x1", "tri_v26_v21_d10x1"),
            ("quad_v28_v26_d10x1_v7_vs_quad_v26_v21_d10x1_v7", "quad_v28_v26_d10x1_v7", "quad_v26_v21_d10x1_v7"),
            ("quint_vs_quad_v26_v21_d10x1_v7", "quint_v28_v26_v21_d10x1_v7", "quad_v26_v21_d10x1_v7"),
            ("sev2_5m_v25_plus_v28_vs_sev2_5m_v25", "sev2_5m_v25_plus_v28", "sev2_5m_v25"),
            ("sev2_5m_v28_v26_d10x1_v25_v7_vs_sev2_5m_v25", "sev2_5m_v28_v26_d10x1_v25_v7", "sev2_5m_v25"),
            ("sev2_6m_plus_v28_v26_vs_sev2_5m_v25", "sev2_6m_plus_v28_v26", "sev2_5m_v25"),
        ):
            if a_k in per_q_def and b_k in per_q_def:
                # paired_family_bootstrap_v8(base, arm, fams) computes delta = arm - base -> pass (ref, new)
                boots[label] = paired_family_bootstrap_v8(per_q_def[b_k], per_q_def[a_k], fams)

        report["panels"][pname] = {
            "n_rows": slate.height,
            "available_models": sorted(pm.keys()),
            "drift_forensics": drift,
            "live_pairwise_corr": corrs,
            "arms": arm_res,
            "paired_bootstraps": boots,
        }

    report["swapguard"] = _eval_swapguard_blend(
        args.v28_live_dir / "swapguard",
        args.sev2_all4_dir / "live_sg/swapguard",
        arms,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[analyze_v28_live] wrote {args.out}", flush=True)
    for pname, pdata in report["panels"].items():
        print(f"\n=== LIVE {pname.upper()} ({pdata['n_rows']} rows) ===", flush=True)
        for aname, arec in pdata["arms"].items():
            print(
                f"  {aname:32s} def={arec['def_mrr25']:.5f} (T1 {arec['def_t1']*100:5.2f}%) "
                f"norag={arec['norag_mrr25']:.5f} lift={arec['rag_lift']:+.5f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
