"""Post-hoc ensemble selection, spike diagnostics, & 5,000-draw family-cluster bootstrap for `v10-RC2-Final`.

Reads the saved `eval_summary.json`, `scored_slate.parquet`, and `per_model.npz` files from
`eval_h1_np500_w1.py --save-per-model` across unsealed `H1` (`154q` Zero-CE), `NP500` (`500q`,
V4-embargoed), and `SwapGuard` (`NP500-k64`) — ZERO sealed `H2` access, ZERO extra GPU passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    paired_family_bootstrap,
)
from casmi.v10_native.serve import (  # noqa: E402
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
)

OLD_RC1_REF = {"h1": 0.62570, "np500": 0.75240}

SOLO_ORDER = [
    ("solo_v21_pf3_g8", ["v21_zeroce_peakduel_pf3_g8"]),
    ("solo_d10x_v1_pf3_g8", ["data10x_v1_pf3_g8"]),
    ("solo_v7_pf3_g8", ["v7_arch_pf3_g8"]),
    ("solo_v23_d384", ["v23_scale384_zeroce_pf3"]),
    ("solo_v19_c1rag", ["v19_peakduel_s3_c1rag"]),
    ("solo_d10x_v3", ["data10x_v3_c1rag"]),
    ("solo_d10x_v1_c1rag", ["data10x_v1_c1rag"]),
    ("solo_v7_c1v3", ["v7_arch_c1_unified_v3"]),
]

ENSEMBLE_ARMS: list[tuple[str, list[str]]] = [
    (
        "RC1+Calib-orig",
        [
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
            "data10x_v1_c1rag",
            "v7_arch_c1_unified_v3",
        ],
    ),
    (
        "RC1+Calib",
        [
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
        ],
    ),
    (
        "RC2-Core4",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
        ],
    ),
    (
        "RC2-NoV23",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "RC2-V19",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v19_peakduel_s3_c1rag",
        ],
    ),
    (
        "RC2-V23-V19",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v7_arch_pf3_g8",
            "v19_peakduel_s3_c1rag",
        ],
    ),
    (
        "RC2-V23-V3",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v7_arch_pf3_g8",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "RC2-5m",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "RC2-5m-V19",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
        ],
    ),
    (
        "Alt4-V23-D10x1-V7-D10x3",
        [
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "Alt4-V23-D10x1-V7-V19",
        [
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
        ],
    ),
    (
        "Alt4-V23-V7-V19-D10x3",
        [
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "Alt5-NoV21",
        [
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
        ],
    ),
]


def _proj_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    if n_queries <= 0:
        return 0.0
    return round((wall_s / float(n_queries)) * 400.0 * 3.0 / 60.0, 2)


def _load_per_model_npz(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    data = np.load(npz_path, allow_pickle=False)
    names = [str(x) for x in data["ckpt_names"].tolist()]
    out: dict[str, dict[str, np.ndarray]] = {}
    for idx, name in enumerate(names):
        out[name] = {
            field: np.asarray(data[f"m{idx}__{field}"], dtype=np.float64)
            for field in ("rag", "norag", "fwd", "p_absent")
        }
    return out


def _nan_check(per_model: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, int]]:
    res: dict[str, dict[str, int]] = {}
    for name, fields in per_model.items():
        res[name] = {f: int((~np.isfinite(arr)).sum()) for f, arr in fields.items()}
    return res


def _spike_diagnostics(
    scored_slate: pl.DataFrame,
    owners: pl.DataFrame,
    per_model: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict]:
    truth_join = scored_slate.select("qid", "metric_key").join(
        owners.select(pl.col("qid").cast(pl.Int64), "truth_key"),
        on="qid",
        how="left",
    )
    is_true = (truth_join["metric_key"] == truth_join["truth_key"]).fill_null(False).to_numpy()
    out: dict[str, dict] = {}
    for name, fields in per_model.items():
        delta = fields["rag"] - fields["norag"]
        gt10 = delta > 10.0
        gt5 = delta > 5.0
        n10 = int(gt10.sum())
        n10_true = int((gt10 & is_true).sum())
        n5 = int(gt5.sum())
        n5_true = int((gt5 & is_true).sum())
        out[name] = {
            "n_gt10": n10,
            "n_gt10_true": n10_true,
            "n_gt10_fp": n10 - n10_true,
            "fp_rate_gt10": round((n10 - n10_true) / n10, 4) if n10 > 0 else 0.0,
            "n_gt5": n5,
            "n_gt5_true": n5_true,
            "n_gt5_fp": n5 - n5_true,
            "fp_rate_gt5": round((n5 - n5_true) / n5, 4) if n5 > 0 else 0.0,
            "max_delta": round(float(np.max(delta)), 3),
            "p99_delta": round(float(np.quantile(delta, 0.99)), 3),
            "mean_delta": round(float(np.mean(delta)), 3),
            "sd_delta": round(float(np.std(delta)), 3),
            "min_delta": round(float(np.min(delta)), 3),
        }
    return out


def _compute_swapguard(rt: pl.DataFrame, pm: pl.DataFrame) -> dict:
    rp = rt.select("qid", "ik14", "is_true", pl.col("specuni_norag").alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col("specuni_norag").alias("sc_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", "specuni_norag", 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", "specuni_norag", 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _eval_panel(
    panel_name: str,
    eval_dir: Path,
    owners: pl.DataFrame,
    summary_panel: dict,
    all_arms: list[tuple[str, list[str]]],
    workers: int,
    draws: int,
) -> dict:
    pdir = eval_dir / panel_name
    scored_slate = pl.read_parquet(pdir / "scored_slate.parquet")
    per_model = _load_per_model_npz(pdir / "per_model.npz")
    nan_chk = _nan_check(per_model)
    spikes = _spike_diagnostics(scored_slate, owners, per_model)

    meta_by_name = {Path(m["ckpt"]).parent.name: m for m in summary_panel["models"]}
    grp_ids = scored_slate["qid"].to_numpy()
    n_q = int(owners.height)
    fams = owners["family"].to_numpy()
    dec_default = V10NativeDecisionParams()
    dec_wc2_0 = replace(dec_default, w_c2_lo=0.0, w_c2_hi=0.0)
    dec_no_ana = replace(dec_default, w_ana_tan=0.0)

    key_map: dict[str, str] | None = None
    arms_out: dict[str, dict] = {}
    rr_default_by_arm: dict[str, np.ndarray] = {}
    rr_cap4_by_arm: dict[str, np.ndarray] = {}

    for arm_name, models in all_arms:
        if any(m not in per_model for m in models):
            continue
        su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
            [per_model[m]["rag"] for m in models],
            [per_model[m]["norag"] for m in models],
            [per_model[m]["fwd"] for m in models],
            [per_model[m]["p_absent"] for m in models],
            grp_ids,
        )
        arm_slate = scored_slate.with_columns(
            pl.Series("specuni_rag", su_rag),
            pl.Series("specuni_norag", su_norag),
            pl.Series("specuni_fwd", su_fwd),
            pl.Series("specuni_p_absent", su_pabs),
        )
        # 1. Default (main config: global_sd + pi_bias=-2.40 + w_hm_adv=0.35 + ana_tan)
        _, top25, key_map, diag = allocate_v10_native_slots(
            arm_slate, params=dec_default, top_slots=25, key_map=key_map, workers=workers
        )
        rr_def, rk_def, _ = eval_issued_rr(top25, owners, workers=workers)
        rr_default_by_arm[arm_name] = rr_def

        # 2. Pure SpecUni-RAG (wc2=0)
        _, top25_w0, key_map, _ = allocate_v10_native_slots(
            arm_slate, params=dec_wc2_0, top_slots=25, key_map=key_map, workers=workers
        )
        rr_w0, rk_w0, _ = eval_issued_rr(top25_w0, owners, workers=workers)

        # 3. Default without ana_tan (diagnostic to isolate ana_tan contribution)
        _, top25_na, key_map, _ = allocate_v10_native_slots(
            arm_slate, params=dec_no_ana, top_slots=25, key_map=key_map, workers=workers
        )
        rr_na, _, _ = eval_issued_rr(top25_na, owners, workers=workers)

        # 4. NoRAG diagnostic (replaces specuni_rag with specuni_norag)
        _, top25_nr, key_map, _ = allocate_v10_native_slots(
            arm_slate.with_columns(pl.col("specuni_norag").alias("specuni_rag")),
            params=dec_default,
            top_slots=25,
            key_map=key_map,
            workers=workers,
        )
        rr_nr, _, _ = eval_issued_rr(top25_nr, owners, workers=workers)

        # 5. Diagnostic rag_delta_cap=4.0 & 5.0 (cap per-model rag - norag <= +cap before global_sd combine)
        su_rag_c4, _, _, _ = combine_specuni_ensemble(
            [np.minimum(per_model[m]["rag"], per_model[m]["norag"] + 4.0) for m in models],
            [per_model[m]["norag"] for m in models],
            [per_model[m]["fwd"] for m in models],
            [per_model[m]["p_absent"] for m in models],
            grp_ids,
        )
        _, top25_c4, key_map, _ = allocate_v10_native_slots(
            arm_slate.with_columns(pl.Series("specuni_rag", su_rag_c4)),
            params=dec_default,
            top_slots=25,
            key_map=key_map,
            workers=workers,
        )
        rr_c4, rk_c4, _ = eval_issued_rr(top25_c4, owners, workers=workers)
        rr_cap4_by_arm[arm_name] = rr_c4

        su_rag_c5, _, _, _ = combine_specuni_ensemble(
            [np.minimum(per_model[m]["rag"], per_model[m]["norag"] + 5.0) for m in models],
            [per_model[m]["norag"] for m in models],
            [per_model[m]["fwd"] for m in models],
            [per_model[m]["p_absent"] for m in models],
            grp_ids,
        )
        _, top25_c5, key_map, _ = allocate_v10_native_slots(
            arm_slate.with_columns(pl.Series("specuni_rag", su_rag_c5)),
            params=dec_default,
            top_slots=25,
            key_map=key_map,
            workers=workers,
        )
        rr_c5, rk_c5, _ = eval_issued_rr(top25_c5, owners, workers=workers)

        wall_s = round(sum(float(meta_by_name[m]["wall_s"]) for m in models), 2)
        peak_vram = round(max(float(meta_by_name[m]["peak_vram_gib"]) for m in models), 3)
        mrr_def = float(rr_def.mean())
        mrr_nr = float(rr_nr.mean())
        mrr_c4 = float(rr_c4.mean())
        mrr_c5 = float(rr_c5.mean())
        arms_out[arm_name] = {
            "n_models": len(models),
            "models": models,
            "wall_s": wall_s,
            "proj_2xt4_400q_min": _proj_2xt4_400q_min(wall_s, n_q),
            "peak_vram_gib": peak_vram,
            "default": {
                "mrr25": round(mrr_def, 5),
                "delta_vs_old_rc1": round(mrr_def - OLD_RC1_REF[panel_name], 5),
                "top1": round(float((rk_def == 1).mean()), 5),
                "top5": round(float(((rk_def >= 1) & (rk_def <= 5)).mean()), 5),
                "r25": round(float((rk_def >= 1).mean()), 5),
                "dup_mkey_qids": int(diag["dup_metric_key_qids"]),
            },
            "wc2_0": {
                "mrr25": round(float(rr_w0.mean()), 5),
                "top1": round(float((rk_w0 == 1).mean()), 5),
            },
            "no_ana_tan_mrr25": round(float(rr_na.mean()), 5),
            "ana_tan_lift": round(mrr_def - float(rr_na.mean()), 5),
            "norag_default_mrr25": round(mrr_nr, 5),
            "rag_lift": round(mrr_def - mrr_nr, 5),
            "rag_delta_cap4_diag": {
                "mrr25": round(mrr_c4, 5),
                "delta_vs_default": round(mrr_c4 - mrr_def, 5),
                "top1": round(float((rk_c4 == 1).mean()), 5),
            },
            "rag_delta_cap5_diag": {
                "mrr25": round(mrr_c5, 5),
                "delta_vs_default": round(mrr_c5 - mrr_def, 5),
                "top1": round(float((rk_c5 == 1).mean()), 5),
            },
        }

    # Paired 5,000-draw family-cluster bootstrap vs RC1+Calib-orig and RC1+Calib
    boot_vs_orig: dict[str, dict] = {}
    boot_vs_rc1: dict[str, dict] = {}
    if "RC1+Calib-orig" in rr_default_by_arm:
        base_rr = rr_default_by_arm["RC1+Calib-orig"]
        for arm_name, arm_rr in rr_default_by_arm.items():
            if arm_name == "RC1+Calib-orig":
                continue
            boot_vs_orig[arm_name] = paired_family_bootstrap(base_rr, arm_rr, fams, draws=draws, seed=42)
    if "RC1+Calib" in rr_default_by_arm:
        base_rr = rr_default_by_arm["RC1+Calib"]
        for arm_name, arm_rr in rr_default_by_arm.items():
            if arm_name == "RC1+Calib":
                continue
            boot_vs_rc1[arm_name] = paired_family_bootstrap(base_rr, arm_rr, fams, draws=draws, seed=42)

    return {
        "queries": n_q,
        "families": int(owners["family"].n_unique()),
        "coverage": summary_panel["coverage"],
        "rows_scored": summary_panel["rows_scored"],
        "rows_total": summary_panel["rows_total"],
        "dup_metric_key_qids": summary_panel["dup_metric_key_qids"],
        "peak_vram_gib": summary_panel["peak_vram_gib"],
        "prepacked_cache_peak_mib": summary_panel.get("prepacked_cache_peak_mib", 0.0),
        "union_rag": summary_panel.get("union_rag"),
        "c1_live": summary_panel.get("c1_live"),
        "ana_c2": summary_panel.get("ana_c2"),
        "v4_library_stats": summary_panel.get("v4_library_stats"),
        "nan_check": nan_chk,
        "spikes": spikes,
        "arms": arms_out,
        "bootstrap_vs_RC1_orig": boot_vs_orig,
        "bootstrap_vs_RC1_pf3": boot_vs_rc1,
    }


def _eval_swapguard_arms(eval_dir: Path, all_arms: list[tuple[str, list[str]]]) -> dict:
    sg_dir = eval_dir / "swapguard"
    tbl = pl.read_parquet(sg_dir / "np500_table_k64.parquet")
    prm = pl.read_parquet(sg_dir / "np500_table_perm_k64.parquet")
    pm_tbl = _load_per_model_npz(sg_dir / "per_model_table.npz")
    pm_prm = _load_per_model_npz(sg_dir / "per_model_table_perm.npz")
    rt_q = tbl["qid"].to_numpy()
    pm_q = prm["qid"].to_numpy()

    arms_out: dict[str, dict] = {}
    for arm_name, models in all_arms:
        if any(m not in pm_tbl for m in models):
            continue
        _, rt_nr, _, _ = combine_specuni_ensemble(
            [pm_tbl[m]["rag"] for m in models],
            [pm_tbl[m]["norag"] for m in models],
            [pm_tbl[m]["fwd"] for m in models],
            [pm_tbl[m]["p_absent"] for m in models],
            rt_q,
        )
        _, pm_nr, _, _ = combine_specuni_ensemble(
            [pm_prm[m]["rag"] for m in models],
            [pm_prm[m]["norag"] for m in models],
            [pm_prm[m]["fwd"] for m in models],
            [pm_prm[m]["p_absent"] for m in models],
            pm_q,
        )
        arms_out[arm_name] = _compute_swapguard(
            tbl.with_columns(pl.Series("specuni_norag", rt_nr)),
            prm.with_columns(pl.Series("specuni_norag", pm_nr)),
        )
    return {
        "nan_check_table": _nan_check(pm_tbl),
        "nan_check_perm": _nan_check(pm_prm),
        "arms": arms_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    summary = json.loads((args.eval_dir / "eval_summary.json").read_text())
    h1_panel = load_h1_panel(args.data_root, include_archived_plugins=False)
    np_panel = load_np500_panel(args.data_root, include_archived_plugins=False)
    all_arms = SOLO_ORDER + ENSEMBLE_ARMS

    report = {
        "eval_meta": {
            "use_union_rag": summary.get("use_union_rag"),
            "specembed_v2": summary.get("specembed_v2"),
            "specembed_ckpt": summary.get("specembed_ckpt"),
            "specembed_index": summary.get("specembed_index"),
            "library_root": summary.get("library_root"),
            "c1_ckpt": summary.get("c1_ckpt"),
            "config": summary.get("config"),
            "wall_s": summary.get("wall_s"),
            "usage": summary.get("usage"),
        },
        "h1": _eval_panel("h1", args.eval_dir, h1_panel.owners, summary["panels"]["h1"], all_arms, args.workers, args.draws),
        "np500": _eval_panel("np500", args.eval_dir, np_panel.owners, summary["panels"]["np500"], all_arms, args.workers, args.draws),
        "swapguard": _eval_swapguard_arms(args.eval_dir, all_arms),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out}", flush=True)

    # Compact console summary table
    print("\n=== SOLO & ENSEMBLE SUMMARY ===")
    hdr = f"{'Arm':<20} | {'H1 def (T1)':<18} | {'H1 NoRAG':>8} | {'H1 cap4':>8} | {'NP500 def (T1)':<18} | {'NP NoRAG':>8} | {'NP cap4':>8} | {'SG right/perm/rho':<24} | {'VRAM':>6} | {'2xT4(NP)':>8}"
    print(hdr)
    print("-" * len(hdr))
    for arm_name, _ in all_arms:
        if arm_name not in report["h1"]["arms"]:
            continue
        h = report["h1"]["arms"][arm_name]
        n = report["np500"]["arms"][arm_name]
        s = report["swapguard"]["arms"][arm_name]
        vram = max(h["peak_vram_gib"], n["peak_vram_gib"])
        sg_str = f"{s['right']:.5f}/{s['perm']:.5f}/{s['median_rho']:.4f}{'' if s['gate_pass'] else ' FAIL'}"
        print(
            f"{arm_name:<20} | {h['default']['mrr25']:.5f} ({h['default']['top1']*100:5.2f}%) "
            f"| {h['norag_default_mrr25']:.5f} | {h['rag_delta_cap4_diag']['mrr25']:.5f} "
            f"| {n['default']['mrr25']:.5f} ({n['default']['top1']*100:5.2f}%) "
            f"| {n['norag_default_mrr25']:.5f} | {n['rag_delta_cap4_diag']['mrr25']:.5f} "
            f"| {sg_str:<24} | {vram:5.3f}G | {n['proj_2xt4_400q_min']:6.2f}m"
        )

    print("\n=== SPIKES (rag - norag > 10 / > 5) ===")
    for panel_k in ("h1", "np500"):
        print(f"-- {panel_k.upper()} --")
        for mname, st in report[panel_k]["spikes"].items():
            print(
                f"  {mname:<28}: >10={st['n_gt10']:2d} (true={st['n_gt10_true']:2d}, FP={st['n_gt10_fp']:2d}) "
                f"| >5={st['n_gt5']:3d} (true={st['n_gt5_true']:2d}, FP={st['n_gt5_fp']:3d}) "
                f"| min={st['min_delta']:6.2f} mean={st['mean_delta']:+5.2f} max={st['max_delta']:6.2f}"
            )

    print("\n=== PAIRED 5,000-DRAW BOOTSTRAP (vs RC1+Calib-orig & RC1+Calib) ===")
    for ref_key, label in (("bootstrap_vs_RC1_orig", "vs RC1+Calib-orig"), ("bootstrap_vs_RC1_pf3", "vs RC1+Calib(pf3)")):
        print(f"-- {label} --")
        for arm_name, _ in ENSEMBLE_ARMS:
            hb = report["h1"][ref_key].get(arm_name)
            nb = report["np500"][ref_key].get(arm_name)
            if hb is None or nb is None:
                continue
            h_sig = "*" if (hb["ci95"][0] > 0 or hb["ci95"][1] < 0) else " "
            n_sig = "*" if (nb["ci95"][0] > 0 or nb["ci95"][1] < 0) else " "
            print(
                f"  {arm_name:<16} | H1: {hb['delta']:+.5f}{h_sig} [{hb['ci95'][0]:+.5f}, {hb['ci95'][1]:+.5f}] (+{hb['rescues']}/-{hb['harms']}) "
                f"| NP500: {nb['delta']:+.5f}{n_sig} [{nb['ci95'][0]:+.5f}, {nb['ci95'][1]:+.5f}] (+{nb['rescues']}/-{nb['harms']})"
            )


if __name__ == "__main__":
    main()
