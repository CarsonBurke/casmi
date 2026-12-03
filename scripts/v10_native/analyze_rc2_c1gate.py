"""Zero-DOF 4-panel analysis (`H1`, `NP500`, `W1`, `SwapGuard`) for `v10-rc2-c1gate`.

Compares:
  - Pass A (`SpecEmbed-ANN v2` Union RAG + `c1_min_prob=0.70` / `0.80`) on H1, NP500, W1, SwapGuard
  - Pass B (`Flash-only` RAG + `c1_min_prob=0.70` / `0.80` with `C1PeakFormer v3` + `library_open_v2 406k`) on H1, NP500
  - Zero-DOF decisions: `w_ana_tan in {0.0, 0.15}` and `rag_delta_cap in {None, 5.0}`
  - Exact 5,000-draw paired family-cluster bootstrap vs `RC1+Calib-orig`, `RC1+Calib(pf3)`, and uncapped W1 `C1_175`
  - Exact `rag - norag` spike counts (`>10`, `>5`) & within-query `std(rag)/std(norag)` diagnostics (`v21` variance audit)

STRICT COMPLIANCE: Unsealed panels ONLY — ZERO sealed `H2` access.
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
from casmi.specworld.data import check_unsealed  # noqa: E402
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

SOLO_ARMS: list[tuple[str, list[str]]] = [
    ("solo_v21_pf3_g8", ["v21_zeroce_peakduel_pf3_g8"]),
    ("solo_d10x_v1_pf3_g8", ["data10x_v1_pf3_g8"]),
    ("solo_v7_pf3_g8", ["v7_arch_pf3_g8"]),
    ("solo_v23_d384", ["v23_scale384_zeroce_pf3"]),
    ("solo_v19_c1rag", ["v19_peakduel_s3_c1rag"]),
    ("solo_d10x_v3", ["data10x_v3_c1rag"]),
]

ENSEMBLE_ARMS: list[tuple[str, list[str]]] = [
    (
        "RC1+Calib(pf3)",
        ["v19_peakduel_s3_c1rag", "data10x_v3_c1rag", "data10x_v1_pf3_g8", "v7_arch_pf3_g8"],
    ),
    (
        "RC2-Core4",
        ["v21_zeroce_peakduel_pf3_g8", "data10x_v1_pf3_g8", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3"],
    ),
    (
        "RC2-NoV23",
        ["v21_zeroce_peakduel_pf3_g8", "data10x_v1_pf3_g8", "v7_arch_pf3_g8", "data10x_v3_c1rag"],
    ),
    (
        "RC2-V19",
        ["v21_zeroce_peakduel_pf3_g8", "data10x_v1_pf3_g8", "v7_arch_pf3_g8", "v19_peakduel_s3_c1rag"],
    ),
    (
        "RC2-V23-V19",
        ["v21_zeroce_peakduel_pf3_g8", "v23_scale384_zeroce_pf3", "v7_arch_pf3_g8", "v19_peakduel_s3_c1rag"],
    ),
    (
        "RC2-V23-V3",
        ["v21_zeroce_peakduel_pf3_g8", "v23_scale384_zeroce_pf3", "v7_arch_pf3_g8", "data10x_v3_c1rag"],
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
        ["data10x_v1_pf3_g8", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "data10x_v3_c1rag"],
    ),
    (
        "Alt4-V23-D10x1-V7-V19",
        ["data10x_v1_pf3_g8", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "v19_peakduel_s3_c1rag"],
    ),
    (
        "Alt4-V23-V7-V19-D10x3",
        ["v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "v19_peakduel_s3_c1rag", "data10x_v3_c1rag"],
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
    (
        "All6-Diag",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
        ],
    ),
]

RC1_ORIG_MODELS = [
    "v19_peakduel_s3_c1rag",
    "data10x_v3_c1rag",
    "data10x_v1_c1rag",
    "v7_arch_c1_unified_v3",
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
    return {name: {f: int((~np.isfinite(arr)).sum()) for f, arr in fields.items()} for name, fields in per_model.items()}


def _spike_and_sd_diagnostics(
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
    qids = scored_slate["qid"].to_numpy()
    uniq_q = np.unique(qids)
    q_idx = [np.flatnonzero(qids == q) for q in uniq_q]

    out: dict[str, dict] = {}
    for name, fields in per_model.items():
        rag = fields["rag"]
        norag = fields["norag"]
        delta = rag - norag
        gt10 = delta > 10.0
        gt5 = delta > 5.0
        n10 = int(gt10.sum())
        n10_true = int((gt10 & is_true).sum())
        n5 = int(gt5.sum())
        n5_true = int((gt5 & is_true).sum())

        sd_ratios = []
        q_d_sds = []
        for idx in q_idx:
            s_nr = float(np.std(norag[idx]))
            s_rg = float(np.std(rag[idx]))
            if s_nr > 1e-6:
                sd_ratios.append(s_rg / s_nr)
            q_d_sds.append(float(np.std(delta[idx])))

        out[name] = {
            "n_gt10": n10,
            "n_gt10_true": n10_true,
            "n_gt10_fp": n10 - n10_true,
            "n_gt5": n5,
            "n_gt5_true": n5_true,
            "n_gt5_fp": n5 - n5_true,
            "min_delta": round(float(np.min(delta)), 3),
            "mean_delta": round(float(np.mean(delta)), 3),
            "sd_delta": round(float(np.std(delta)), 3),
            "p99_delta": round(float(np.quantile(delta, 0.99)), 3),
            "max_delta": round(float(np.max(delta)), 3),
            "q_sd_ratio_median": round(float(np.median(sd_ratios)), 4) if sd_ratios else 1.0,
            "q_sd_ratio_p90": round(float(np.quantile(sd_ratios, 0.90)), 4) if sd_ratios else 1.0,
            "q_d_sd_median": round(float(np.median(q_d_sds)), 4) if q_d_sds else 0.0,
        }
    return out


def _compute_rc1_orig_rr(
    rc1_ref_dir: Path,
    panel_name: str,
    owners: pl.DataFrame,
    workers: int,
) -> dict[str, np.ndarray]:
    """Compute exact RC1+Calib-orig per-query RR vectors (w_ana_tan=0.15 and 0.0) for paired bootstrap."""
    pdir = rc1_ref_dir / panel_name
    slate = pl.read_parquet(pdir / "scored_slate.parquet")
    pm = _load_per_model_npz(pdir / "per_model.npz")
    grp_ids = slate["qid"].to_numpy()
    su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
        [pm[m]["rag"] for m in RC1_ORIG_MODELS],
        [pm[m]["norag"] for m in RC1_ORIG_MODELS],
        [pm[m]["fwd"] for m in RC1_ORIG_MODELS],
        [pm[m]["p_absent"] for m in RC1_ORIG_MODELS],
        grp_ids,
    )
    arm_slate = slate.with_columns(
        pl.Series("specuni_rag", su_rag),
        pl.Series("specuni_norag", su_norag),
        pl.Series("specuni_fwd", su_fwd),
        pl.Series("specuni_p_absent", su_pabs),
    )
    key_map: dict[str, str] | None = None
    out: dict[str, np.ndarray] = {}
    for tag, w_ana in (("ana15", 0.15), ("ana00", 0.0)):
        dec = replace(V10NativeDecisionParams(), w_ana_tan=w_ana)
        _, top25, key_map, _ = allocate_v10_native_slots(
            arm_slate, params=dec, top_slots=25, key_map=key_map, workers=workers
        )
        rr, _, _ = eval_issued_rr(top25, owners, workers=workers)
        out[tag] = rr
    return out


def _eval_unsealed_panel(
    panel_name: str,
    eval_dir: Path,
    npz_filename: str,
    owners: pl.DataFrame,
    summary_panel: dict,
    all_arms: list[tuple[str, list[str]]],
    workers: int,
    draws: int,
    rc1_orig_rr: dict[str, np.ndarray] | None = None,
) -> dict:
    pdir = eval_dir / panel_name
    scored_slate = pl.read_parquet(pdir / "scored_slate.parquet")
    per_model = _load_per_model_npz(pdir / npz_filename)
    nan_chk = _nan_check(per_model)
    spikes = _spike_and_sd_diagnostics(scored_slate, owners, per_model)

    meta_by_name = {Path(m["ckpt"]).parent.name: m for m in summary_panel["models"]}
    grp_ids = scored_slate["qid"].to_numpy()
    n_q = int(owners.height)
    fams = owners["family"].to_numpy()

    dec_base = V10NativeDecisionParams()
    dec_cfgs = {
        "ana00": replace(dec_base, w_ana_tan=0.0),
        "ana15": replace(dec_base, w_ana_tan=0.15),
    }
    dec_wc2_0 = replace(dec_base, w_c2_lo=0.0, w_c2_hi=0.0, w_ana_tan=0.0)

    key_map: dict[str, str] | None = None
    arms_out: dict[str, dict] = {}
    # rr_store[(setting_key, arm_name)] = rr_array
    rr_store: dict[tuple[str, str], np.ndarray] = {}

    for arm_name, models in all_arms:
        if any(m not in per_model for m in models):
            continue
        wall_s = round(sum(float(meta_by_name[m]["wall_s"]) for m in models), 2)
        peak_vram = round(max(float(meta_by_name[m]["peak_vram_gib"]) for m in models), 3)

        su_by_cap: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for cap_tag, cap_val in (("uncap", None), ("cap5", 5.0)):
            su_by_cap[cap_tag] = combine_specuni_ensemble(
                [per_model[m]["rag"] for m in models],
                [per_model[m]["norag"] for m in models],
                [per_model[m]["fwd"] for m in models],
                [per_model[m]["p_absent"] for m in models],
                grp_ids,
                rag_delta_cap=cap_val,
            )

        su_rag0, su_norag0, su_fwd0, su_pabs0 = su_by_cap["uncap"]
        grid: dict[str, dict] = {}
        for cap_tag in ("uncap", "cap5"):
            su_r, su_nr, su_f, su_pa = su_by_cap[cap_tag]
            arm_slate = scored_slate.with_columns(
                pl.Series("specuni_rag", su_r),
                pl.Series("specuni_norag", su_nr),
                pl.Series("specuni_fwd", su_f),
                pl.Series("specuni_p_absent", su_pa),
            )
            for ana_tag, dec_p in dec_cfgs.items():
                skey = f"{ana_tag}_{cap_tag}"
                _, top25, key_map, diag = allocate_v10_native_slots(
                    arm_slate, params=dec_p, top_slots=25, key_map=key_map, workers=workers
                )
                rr, rk, _ = eval_issued_rr(top25, owners, workers=workers)
                rr_store[(skey, arm_name)] = rr
                mrr = float(rr.mean())
                grid[skey] = {
                    "mrr25": round(mrr, 5),
                    "delta_vs_old_rc1": round(mrr - OLD_RC1_REF[panel_name], 5),
                    "top1": round(float((rk == 1).mean()), 5),
                    "top5": round(float(((rk >= 1) & (rk <= 5)).mean()), 5),
                    "r25": round(float((rk >= 1).mean()), 5),
                    "dup_mkey_qids": int(diag["dup_metric_key_qids"]),
                }

        # NoRAG diagnostic (under w_ana_tan=0.0 and w_ana_tan=0.15)
        nr_slate = scored_slate.with_columns(
            pl.Series("specuni_rag", su_norag0),
            pl.Series("specuni_norag", su_norag0),
            pl.Series("specuni_fwd", su_fwd0),
            pl.Series("specuni_p_absent", su_pabs0),
        )
        norag_out: dict[str, float] = {}
        for ana_tag, dec_p in dec_cfgs.items():
            _, top25_nr, key_map, _ = allocate_v10_native_slots(
                nr_slate, params=dec_p, top_slots=25, key_map=key_map, workers=workers
            )
            rr_nr, _, _ = eval_issued_rr(top25_nr, owners, workers=workers)
            norag_out[ana_tag] = round(float(rr_nr.mean()), 5)

        # Pure SpecUni-RAG (wc2=0, ana=0)
        uncap_slate = scored_slate.with_columns(
            pl.Series("specuni_rag", su_rag0),
            pl.Series("specuni_norag", su_norag0),
            pl.Series("specuni_fwd", su_fwd0),
            pl.Series("specuni_p_absent", su_pabs0),
        )
        _, top25_w0, key_map, _ = allocate_v10_native_slots(
            uncap_slate, params=dec_wc2_0, top_slots=25, key_map=key_map, workers=workers
        )
        rr_w0, rk_w0, _ = eval_issued_rr(top25_w0, owners, workers=workers)

        arms_out[arm_name] = {
            "n_models": len(models),
            "models": models,
            "wall_s": wall_s,
            "proj_2xt4_400q_min": _proj_2xt4_400q_min(wall_s, n_q),
            "peak_vram_gib": peak_vram,
            "grid": grid,
            "norag": norag_out,
            "rag_lift_ana00_uncap": round(grid["ana00_uncap"]["mrr25"] - norag_out["ana00"], 5),
            "rag_lift_ana00_cap5": round(grid["ana00_cap5"]["mrr25"] - norag_out["ana00"], 5),
            "ana_tan_lift_uncap": round(grid["ana15_uncap"]["mrr25"] - grid["ana00_uncap"]["mrr25"], 5),
            "ana_tan_lift_cap5": round(grid["ana15_cap5"]["mrr25"] - grid["ana00_cap5"]["mrr25"], 5),
            "wc2_0_ana00": {
                "mrr25": round(float(rr_w0.mean()), 5),
                "top1": round(float((rk_w0 == 1).mean()), 5),
            },
        }

    # Paired 5k family-cluster bootstraps
    boot_vs_rc1_pf3: dict[str, dict[str, dict]] = {}
    boot_vs_rc1_orig: dict[str, dict[str, dict]] = {}
    for skey in ("ana00_uncap", "ana00_cap5", "ana15_uncap", "ana15_cap5"):
        boot_vs_rc1_pf3[skey] = {}
        if (skey, "RC1+Calib(pf3)") in rr_store:
            base = rr_store[(skey, "RC1+Calib(pf3)")]
            for arm_name, _ in all_arms:
                if arm_name == "RC1+Calib(pf3)" or (skey, arm_name) not in rr_store:
                    continue
                boot_vs_rc1_pf3[skey][arm_name] = paired_family_bootstrap(
                    base, rr_store[(skey, arm_name)], fams, draws=draws, seed=42
                )
        if rc1_orig_rr is not None:
            ana_tag = skey.split("_")[0]
            base_orig = rc1_orig_rr[ana_tag]
            boot_vs_rc1_orig[skey] = {}
            for arm_name, _ in all_arms:
                if (skey, arm_name) not in rr_store:
                    continue
                boot_vs_rc1_orig[skey][arm_name] = paired_family_bootstrap(
                    base_orig, rr_store[(skey, arm_name)], fams, draws=draws, seed=42
                )

    return {
        "npz": npz_filename,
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
        "c1_corpus_dir": summary_panel.get("c1_corpus_dir"),
        "c1_min_prob_diag": summary_panel.get("c1_min_prob_diag"),
        "ana_c2": summary_panel.get("ana_c2"),
        "v4_library_stats": summary_panel.get("v4_library_stats"),
        "nan_check": nan_chk,
        "spikes": spikes,
        "arms": arms_out,
        "bootstrap_vs_RC1_pf3": boot_vs_rc1_pf3,
        "bootstrap_vs_RC1_orig": boot_vs_rc1_orig,
    }


def _eval_w1_panel(
    data_root: Path,
    w1_eval_dir: Path,
    all_arms: list[tuple[str, list[str]]],
    draws: int,
) -> dict:
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    w1_dir = w1_eval_dir / "w1"
    w1_summary = json.loads((w1_eval_dir / "eval_summary.json").read_text())["panels"]["w1"]
    w1_keys = pl.read_parquet(w1_dir / "cands_keys.parquet")
    grp_ids = w1_keys["bag_id"].to_numpy()
    pack = load_w1(data_root, include_v3=True)
    strict_q = pack.queries.filter("guarded")

    c1_path = Path(w1_summary["c1_scores_path"])
    truth_in_ca_bags: set[int] = set()
    if c1_path.is_file():
        w1_c1_df = pl.read_parquet(c1_path)
        truth_in_ca_bags = set(
            w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
            .select("bag_id")
            .unique()["bag_id"]
            .to_list()
        )

    def _score_per_query(arr: np.ndarray) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
        agg = w1_keys.with_columns(pl.Series("_v", arr)).group_by(["bag_id", "ik14"]).agg(pl.col("_v").max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        per = rank_w1(pack.queries, df, ("_sc",))
        strict = per.filter("guarded").sort("bag_id")
        disj = strict.filter(~pl.col("any_candidate_identity_donor"))
        c1_sub = strict.filter(pl.col("cls") == "C1")
        tca_sub = strict.filter(pl.col("bag_id").is_in(list(truth_in_ca_bags))) if truth_in_ca_bags else strict.head(0)
        np_sub = strict.filter(pl.col("pool") == "np")
        e180_sub = strict.filter(pl.col("pool") == "e180")
        metrics = {
            "strict_2736": round(float(strict["_sc"].mean()), 5),
            "strict_top1": round(float((strict["_sc"] == 1.0).mean()), 5),
            "disjoint_1713": round(float(disj["_sc"].mean()), 5),
            "C1_175": round(float(c1_sub["_sc"].mean()), 5),
            "C1_top1": round(float((c1_sub["_sc"] == 1.0).mean()), 5),
            "truth_IN_ca": round(float(tca_sub["_sc"].mean()), 5) if tca_sub.height else None,
            "truth_IN_ca_top1": round(float((tca_sub["_sc"] == 1.0).mean()), 5) if tca_sub.height else None,
            "envnp": round(float(np_sub["_sc"].mean()), 5),
            "e180": round(float(e180_sub["_sc"].mean()), 5),
        }
        rrs = {
            "strict_2736": strict["_sc"].to_numpy(),
            "C1_175": c1_sub["_sc"].to_numpy(),
            "truth_IN_ca": tca_sub["_sc"].to_numpy(),
        }
        fams = {
            "strict_2736": strict["family"].to_numpy(),
            "C1_175": c1_sub["family"].to_numpy(),
            "truth_IN_ca": tca_sub["family"].to_numpy(),
        }
        return metrics, rrs, fams

    npz_files: list[tuple[str, Path]] = [("c1_070", w1_dir / "per_model.npz")]
    p80 = w1_dir / "per_model_c1_080.npz"
    if p80.is_file():
        npz_files.append(("c1_080", p80))

    out_by_thr: dict[str, dict] = {}
    rr_cache: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    fams_ref: dict[str, np.ndarray] = {}

    for thr_tag, npz_p in npz_files:
        pm = _load_per_model_npz(npz_p)
        nan_chk = _nan_check(pm)
        arms_out: dict[str, dict] = {}
        for arm_name, models in all_arms:
            if any(m not in pm for m in models):
                continue
            arm_d: dict[str, dict] = {}
            for cap_tag, cap_val in (("uncap", None), ("cap5", 5.0)):
                su_rag, su_norag, _, _ = combine_specuni_ensemble(
                    [pm[m]["rag"] for m in models],
                    [pm[m]["norag"] for m in models],
                    [pm[m]["fwd"] for m in models],
                    [pm[m]["p_absent"] for m in models],
                    grp_ids,
                    rag_delta_cap=cap_val,
                )
                m_rag, rrs_rag, fams = _score_per_query(su_rag)
                fams_ref = fams
                arm_d[cap_tag] = m_rag
                rr_cache[(thr_tag, cap_tag, arm_name)] = rrs_rag
                if cap_tag == "uncap":
                    m_nr, _, _ = _score_per_query(su_norag)
                    arm_d["norag"] = m_nr

            # Bootstrap cap5 vs uncap on strict_2736, C1_175, truth_IN_ca
            boot_cap5 = {}
            for slc in ("strict_2736", "C1_175", "truth_IN_ca"):
                if len(fams_ref[slc]) > 0:
                    boot_cap5[slc] = paired_family_bootstrap(
                        rr_cache[(thr_tag, "uncap", arm_name)][slc],
                        rr_cache[(thr_tag, "cap5", arm_name)][slc],
                        fams_ref[slc],
                        draws=draws,
                        seed=42,
                    )
            arm_d["boot_cap5_vs_uncap"] = boot_cap5
            arms_out[arm_name] = arm_d

        # Bootstrap each arm vs RC1+Calib(pf3) on uncap & cap5
        boot_vs_rc1: dict[str, dict[str, dict]] = {}
        for cap_tag in ("uncap", "cap5"):
            boot_vs_rc1[cap_tag] = {}
            if (thr_tag, cap_tag, "RC1+Calib(pf3)") in rr_cache:
                base = rr_cache[(thr_tag, cap_tag, "RC1+Calib(pf3)")]
                for arm_name, _ in all_arms:
                    if arm_name == "RC1+Calib(pf3)" or (thr_tag, cap_tag, arm_name) not in rr_cache:
                        continue
                    boot_vs_rc1[cap_tag][arm_name] = {
                        slc: paired_family_bootstrap(
                            base[slc], rr_cache[(thr_tag, cap_tag, arm_name)][slc], fams_ref[slc], draws=draws, seed=42
                        )
                        for slc in ("strict_2736", "C1_175", "truth_IN_ca")
                        if len(fams_ref[slc]) > 0
                    }

        out_by_thr[thr_tag] = {
            "nan_check": nan_chk,
            "arms": arms_out,
            "boot_vs_RC1_pf3": boot_vs_rc1,
        }

    # Bootstrap c1_080 vs c1_070 on uncap
    boot_080_vs_070: dict[str, dict] = {}
    if "c1_080" in out_by_thr:
        for arm_name, _ in all_arms:
            if ("c1_070", "uncap", arm_name) in rr_cache and ("c1_080", "uncap", arm_name) in rr_cache:
                boot_080_vs_070[arm_name] = {
                    slc: paired_family_bootstrap(
                        rr_cache[("c1_070", "uncap", arm_name)][slc],
                        rr_cache[("c1_080", "uncap", arm_name)][slc],
                        fams_ref[slc],
                        draws=draws,
                        seed=42,
                    )
                    for slc in ("strict_2736", "C1_175", "truth_IN_ca")
                    if len(fams_ref[slc]) > 0
                }

    return {
        "summary_meta": {
            "c1_min_prob": w1_summary.get("c1_min_prob"),
            "c1_min_prob_diag": w1_summary.get("c1_min_prob_diag"),
            "peak_vram_gib": w1_summary.get("peak_vram_gib"),
            "specuni_wall_s": w1_summary.get("specuni_wall_s"),
        },
        "thresholds": out_by_thr,
        "boot_c1_080_vs_070_uncap": boot_080_vs_070,
    }


def _eval_swapguard(eval_dir: Path, all_arms: list[tuple[str, list[str]]]) -> dict:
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
        rt_df = tbl.with_columns(pl.Series("specuni_norag", rt_nr))
        pm_df = prm.with_columns(pl.Series("specuni_norag", pm_nr))
        rp = rt_df.select("qid", "ik14", "is_true", pl.col("specuni_norag").alias("sc_r")).join(
            pm_df.select("qid", "ik14", pl.col("specuni_norag").alias("sc_p")),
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
        mrr_r = mrr25_denom(rt_df, "qid", "is_true", "specuni_norag", 500)
        mrr_p = mrr25_denom(pm_df, "qid", "is_true", "specuni_norag", 500)
        arms_out[arm_name] = {
            "right": round(mrr_r, 5),
            "perm": round(mrr_p, 5),
            "median_rho": round(med_rho, 5),
            "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
        }
    return {
        "nan_check_table": _nan_check(pm_tbl),
        "nan_check_perm": _nan_check(pm_prm),
        "arms": arms_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--pass-a-unsealed", type=Path, required=True)
    ap.add_argument("--pass-b-flash", type=Path, required=True)
    ap.add_argument("--pass-a-w1", type=Path, default=None)
    ap.add_argument("--rc1-ref-eval", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    check_unsealed(args.data_root)
    h1_panel = load_h1_panel(args.data_root, include_archived_plugins=False)
    np_panel = load_np500_panel(args.data_root, include_archived_plugins=False)
    all_arms = SOLO_ARMS + ENSEMBLE_ARMS

    rc1_orig_h1 = (
        _compute_rc1_orig_rr(args.rc1_ref_eval, "h1", h1_panel.owners, args.workers)
        if args.rc1_ref_eval is not None and (args.rc1_ref_eval / "h1/per_model.npz").is_file()
        else None
    )
    rc1_orig_np = (
        _compute_rc1_orig_rr(args.rc1_ref_eval, "np500", np_panel.owners, args.workers)
        if args.rc1_ref_eval is not None and (args.rc1_ref_eval / "np500/per_model.npz").is_file()
        else None
    )

    sum_a = json.loads((args.pass_a_unsealed / "eval_summary.json").read_text())
    sum_b = json.loads((args.pass_b_flash / "eval_summary.json").read_text())

    report: dict = {
        "passA_specembed_v2": {
            "meta": {k: sum_a.get(k) for k in ("use_union_rag", "specembed_v2", "c1_ckpt", "config", "wall_s", "usage")},
            "c1_070": {
                "h1": _eval_unsealed_panel(
                    "h1", args.pass_a_unsealed, "per_model.npz", h1_panel.owners, sum_a["panels"]["h1"],
                    all_arms, args.workers, args.draws, rc1_orig_h1,
                ),
                "np500": _eval_unsealed_panel(
                    "np500", args.pass_a_unsealed, "per_model.npz", np_panel.owners, sum_a["panels"]["np500"],
                    all_arms, args.workers, args.draws, rc1_orig_np,
                ),
            },
        },
        "passB_flash_only": {
            "meta": {k: sum_b.get(k) for k in ("use_union_rag", "specembed_v2", "c1_ckpt", "c1_corpus_dir", "config", "wall_s", "usage")},
            "c1_070": {
                "h1": _eval_unsealed_panel(
                    "h1", args.pass_b_flash, "per_model.npz", h1_panel.owners, sum_b["panels"]["h1"],
                    all_arms, args.workers, args.draws, rc1_orig_h1,
                ),
                "np500": _eval_unsealed_panel(
                    "np500", args.pass_b_flash, "per_model.npz", np_panel.owners, sum_b["panels"]["np500"],
                    all_arms, args.workers, args.draws, rc1_orig_np,
                ),
            },
        },
        "swapguard": _eval_swapguard(args.pass_a_unsealed, all_arms),
    }

    for pass_k, pdir, summ in (
        ("passA_specembed_v2", args.pass_a_unsealed, sum_a),
        ("passB_flash_only", args.pass_b_flash, sum_b),
    ):
        if (pdir / "h1/per_model_c1_080.npz").is_file() and (pdir / "np500/per_model_c1_080.npz").is_file():
            report[pass_k]["c1_080"] = {
                "h1": _eval_unsealed_panel(
                    "h1", pdir, "per_model_c1_080.npz", h1_panel.owners, summ["panels"]["h1"],
                    all_arms, args.workers, args.draws, rc1_orig_h1,
                ),
                "np500": _eval_unsealed_panel(
                    "np500", pdir, "per_model_c1_080.npz", np_panel.owners, summ["panels"]["np500"],
                    all_arms, args.workers, args.draws, rc1_orig_np,
                ),
            }

    if args.pass_a_w1 is not None and (args.pass_a_w1 / "w1/per_model.npz").is_file():
        report["w1"] = _eval_w1_panel(args.data_root, args.pass_a_w1, all_arms, args.draws)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out}\n", flush=True)

    # Concise comparison tables
    for pass_k in ("passA_specembed_v2", "passB_flash_only"):
        for thr_k in ("c1_070", "c1_080"):
            if thr_k not in report[pass_k]:
                continue
            h1d = report[pass_k][thr_k]["h1"]
            npd = report[pass_k][thr_k]["np500"]
            print(f"=== {pass_k.upper()} | {thr_k} (H1 & NP500) ===")
            hdr = (
                f"{'Arm':<23} | {'H1 a0/u':>7} {'a0/c5':>7} {'a15/u':>7} {'a15/c5':>7} {'NoRAG':>7} | "
                f"{'NP a0/u':>7} {'a0/c5':>7} {'a15/u':>7} {'a15/c5':>7} {'NoRAG':>7} | {'2xT4':>6}"
            )
            print(hdr)
            print("-" * len(hdr))
            for arm_name, _ in all_arms:
                if arm_name not in h1d["arms"]:
                    continue
                hg = h1d["arms"][arm_name]["grid"]
                ng = npd["arms"][arm_name]["grid"]
                print(
                    f"{arm_name:<23} | "
                    f"{hg['ana00_uncap']['mrr25']:7.5f} {hg['ana00_cap5']['mrr25']:7.5f} "
                    f"{hg['ana15_uncap']['mrr25']:7.5f} {hg['ana15_cap5']['mrr25']:7.5f} "
                    f"{h1d['arms'][arm_name]['norag']['ana00']:7.5f} | "
                    f"{ng['ana00_uncap']['mrr25']:7.5f} {ng['ana00_cap5']['mrr25']:7.5f} "
                    f"{ng['ana15_uncap']['mrr25']:7.5f} {ng['ana15_cap5']['mrr25']:7.5f} "
                    f"{npd['arms'][arm_name]['norag']['ana00']:7.5f} | "
                    f"{npd['arms'][arm_name]['proj_2xt4_400q_min']:5.2f}m"
                )
            print()
            if thr_k == "c1_070":
                print(f"--- SPIKES & Q_SD_RATIO ({pass_k}, {thr_k}) ---")
                for pk, pd in (("H1", h1d), ("NP500", npd)):
                    print(f"  [{pk}] c1_live={pd.get('c1_live')}")
                    for mn, st in pd["spikes"].items():
                        print(
                            f"    {mn:<28}: >10={st['n_gt10']:2d} (T={st['n_gt10_true']:2d}/FP={st['n_gt10_fp']:2d}) "
                            f">5={st['n_gt5']:4d} (T={st['n_gt5_true']:2d}/FP={st['n_gt5_fp']:4d}) "
                            f"| min={st['min_delta']:6.2f} mean={st['mean_delta']:+5.2f} max={st['max_delta']:6.2f} "
                            f"| sd_rat_p50={st['q_sd_ratio_median']:.3f} p90={st['q_sd_ratio_p90']:.3f} q_d_sd={st['q_d_sd_median']:.3f}"
                        )
                print()

    if "w1" in report:
        print("=== W1 (strict_2736 / C1_175 / truth_IN_ca) ===")
        for thr_k, td in report["w1"]["thresholds"].items():
            print(f"-- {thr_k} --")
            hdr = f"{'Arm':<23} | {'str_u':>7} {'str_c5':>7} {'C1_u':>7} {'C1_c5':>7} {'tCA_u':>7} {'tCA_c5':>7} | {'d_C1(c5-u)':>12} {'d_tCA(c5-u)':>12}"
            print(hdr)
            print("-" * len(hdr))
            for arm_name, _ in all_arms:
                if arm_name not in td["arms"]:
                    continue
                ad = td["arms"][arm_name]
                bc1 = ad["boot_cap5_vs_uncap"].get("C1_175", {})
                btca = ad["boot_cap5_vs_uncap"].get("truth_IN_ca", {})
                s1 = "*" if bc1 and (bc1["ci95"][0] > 0 or bc1["ci95"][1] < 0) else " "
                s2 = "*" if btca and (btca["ci95"][0] > 0 or btca["ci95"][1] < 0) else " "
                print(
                    f"{arm_name:<23} | "
                    f"{ad['uncap']['strict_2736']:7.5f} {ad['cap5']['strict_2736']:7.5f} "
                    f"{ad['uncap']['C1_175']:7.5f} {ad['cap5']['C1_175']:7.5f} "
                    f"{ad['uncap']['truth_IN_ca']:7.5f} {ad['cap5']['truth_IN_ca']:7.5f} | "
                    f"{bc1.get('delta', 0.0):+11.5f}{s1} {btca.get('delta', 0.0):+11.5f}{s2}"
                )
            print()


if __name__ == "__main__":
    main()
