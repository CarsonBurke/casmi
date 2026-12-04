"""Strict 5-Fold Family-Grouped W1 OOF CV & Zero-Shot Multi-Channel Gate for `v12-CommonKey`.

Strict compliance:
  - ZERO sealed H2 access (`check_unsealed`), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure.
  - Strictly out-of-fold on W1 across EVERY fitted component (`Arm1WithinFormulaModel`,
    `ConformalNoveltyModel`, `CommonKeyPosteriorModel`) using 5 family-grouped folds!
  - Evaluates against BOTH deployed `v8-release` (0.526 LB) AND `v11-Unify` (`cf_e2ev2_v28_hyb_d90`)
    on the zero-H2 Board-Matched Evaluation Gate (`BMG`), `W1` (all/C1/C2/C3/C3_np/C3_nppub/EnvNP),
    `H1`, `NP500` (overall + `[M+Na]+` + `Neg` + `Zero-CE`), and `SwapGuard`.
  - Reports standalone `ConformalNoveltyModel` + full 9-feature `P_abs(S)` AUCs,
    exact `SpecUni v29` zero-shot delta on `H1` & `NP500`, round-trip serialization parity,
    and exports the winning bundle to `configs/v12_commonkey_bundle.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    evaluate_board_matched_gate,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    dedupe_to_common_keys,
    score_common_key_bundle,
)
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    SEV2_7M_NAMES,
    V8_E0_DIR,
    _attach_fh_and_specuni,
    _build_truth_mask,
    _combine_specuni_from_per_model,
    _eval_swapguard,
    _load_np500_strata,
    _load_per_model_npz,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_commonkey.diag_oracles_and_retrodiction import _extract_query_meta_h1_np  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
V29_LIVE = check_unsealed(DATA / "tmp/specuni_v29_clean_scratch_20261203/live_v10")
OUT_DIR = DATA / "tmp/v12_commonkey_20261203"


@dataclass(frozen=True)
class CommonKeyArmSpec:
    name: str
    desc: str
    specuni_tag: str  # "5m_v28" or "7m"
    c3_slate_prior: float = 0.12
    gamma_h_floor: float = 0.80
    w_phys_wf: float = 0.30
    hyp_phys_wf: float = 0.80
    w_fh_member: float = 0.15


def _compute_novelty_aucs(
    w1_sig: np.ndarray,
    h1_sig: np.ndarray,
    np_sig: np.ndarray,
    c3_np_m: np.ndarray,
    c3_npp_m: np.ndarray,
    c2_npp_m: np.ndarray,
) -> dict[str, float]:
    w1_s = np.nan_to_num(w1_sig, nan=0.0)
    h1_s = np.nan_to_num(h1_sig, nan=0.0)
    np_s = np.nan_to_num(np_sig, nan=0.0)
    return {
        "c3_nppub_vs_c2_nppub": round(
            float(roc_auc_score(np.r_[np.ones(c3_npp_m.sum()), np.zeros(c2_npp_m.sum())], np.r_[w1_s[c3_npp_m], w1_s[c2_npp_m]])),
            4,
        ),
        "c3_np_vs_c2_nppub": round(
            float(roc_auc_score(np.r_[np.ones(c3_np_m.sum()), np.zeros(c2_npp_m.sum())], np.r_[w1_s[c3_np_m], w1_s[c2_npp_m]])),
            4,
        ),
        "c3_np_vs_h1": round(
            float(roc_auc_score(np.r_[np.ones(c3_np_m.sum()), np.zeros(len(h1_s))], np.r_[w1_s[c3_np_m], h1_s])),
            4,
        ),
        "c3_np_vs_np500": round(
            float(roc_auc_score(np.r_[np.ones(c3_np_m.sum()), np.zeros(len(np_s))], np.r_[w1_s[c3_np_m], np_s])),
            4,
        ),
    }


def _check_kill_gates(
    bmg_scalars: dict[str, float],
    v11_bmg: float,
    v8_w1_c1: float,
    sg: dict,
    h1_pi_slate_gt50: float,
    v11_h1_pi_gt50: float,
) -> dict[str, bool]:
    """Evaluate all 8 hard kill gates at full float64 precision (never rounded display values)."""
    bmg_val = float(bmg_scalars["bmg"])
    h1_val = float(bmg_scalars["h1"])
    np500_val = float(bmg_scalars["np500"])
    w1_c2_val = float(bmg_scalars["w1_c2"])
    w1_c3_np_val = float(bmg_scalars["w1_c3_np"])
    w1_c1_val = float(bmg_scalars["w1_c1"])
    gates = {
        "beat_v11_bmg": bool(bmg_val > float(v11_bmg)),
        "h1_ge_0610": bool(h1_val >= 0.610),
        "np500_ge_0845": bool(np500_val >= 0.845),
        "w1_c2_ge_0855": bool(w1_c2_val >= 0.855),
        "w1_c3_np_ge_0740": bool(w1_c3_np_val >= 0.740),
        "w1_c1_ge_0820": bool(w1_c1_val >= 0.820 and (float(v8_w1_c1) - w1_c1_val) <= 0.0051),
        "swapguard_pass": bool(sg["gate_pass"]),
        "h1_pi_gt50_cut_50pct": bool(float(h1_pi_slate_gt50) <= 0.5 * float(v11_h1_pi_gt50)),
    }
    gates["ALL_PASS"] = all(gates.values())
    return gates


def _select_and_export_winner(
    results: dict[str, dict],
    bundles: dict[str, CommonKeyBundle],
    bundle_out: Path,
) -> str:
    """Export the highest-BMG passing arm; raise and refuse to overwrite `bundle_out` if NO arm passes all gates."""
    passing = [
        nm
        for nm, r in results.items()
        if bool(r["kill_gates"].get("ALL_PASS")) and bool(r["kill_gates"].get("swapguard_pass"))
    ]
    if not passing:
        failed_summary = {
            nm: [k for k, v in r["kill_gates"].items() if k != "ALL_PASS" and not v]
            for nm, r in results.items()
        }
        raise RuntimeError(
            f"Refusing to export v12-CommonKey bundle to {bundle_out}: NO arm passed all hard kill gates "
            f"(including SwapGuard). Failures: {failed_summary}"
        )
    winner_name = max(
        passing,
        key=lambda nm: (
            float(results[nm]["scalars"]["bmg"]),
            float(results[nm]["scalars"]["h1"]) + float(results[nm]["scalars"]["np500"]),
        ),
    )
    bundles[winner_name].save(bundle_out)
    return winner_name


def _fit_arm1_wf(
    slots: pl.DataFrame,
    truth_mask: np.ndarray,
    owners: pl.DataFrame,
    phys: PurePhysicsModel,
    sf_w: slotfill.Weights,
    *,
    w_phys_wf: float = 0.30,
    hyp_phys_wf: float = 0.80,
) -> Arm1WithinFormulaModel:
    """Fit Arm1 strictly on training-fold DB members (avoiding edit-contaminated w_c2_lo inflation),
    then serve within-formula member reordering (`cross_formula_member=False`) with calibrated physics weight.
    """
    a1_cf = Arm1WithinFormulaModel.fit(
        slots,
        truth_mask,
        owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        extra_plugin_cols=("c1_prob",),
        l2=0.05,
        l2_gate=0.10,
        use_class_weights=True,
        fit_hyp_upgrade=True,
        cross_formula_member=True,
        additive_phys=True,
        score_written_hyp_phys=True,
        null_safe_f0=True,
        fit_hyp_fh=False,
    )
    return replace(
        a1_cf,
        cross_formula_member=False,
        w_phys=w_phys_wf,
        hyp_phys_weight=max(float(a1_cf.hyp_phys_weight), hyp_phys_wf),
    )


def _eval_v29_zeroshot_delta(
    panel_name: str,
    base_slots: pl.DataFrame,
    owners: pl.DataFrame,
    qmeta: pl.DataFrame,
    bundle: CommonKeyBundle,
    sf_w: slotfill.Weights,
    su_names: tuple[str, ...],
    v28_dir: Path,
    km: dict[str, str],
    workers: int,
) -> dict[str, float]:
    """Compute exact zero-shot SpecUni v29 ensemble delta (`+v29`) on H1 or NP500 using identical global_sd standardization."""
    live_dir = check_unsealed(V29_LIVE / panel_name)
    slate_path = check_unsealed(live_dir / "scored_slate.parquet")
    npz_path = check_unsealed(live_dir / "per_model.npz")
    if not slate_path.exists() or not npz_path.exists():
        return {"available": False}

    sub_name = "h1" if panel_name == "h1" else "np500"
    base_dir = check_unsealed(V11_CACHE / f"su6m_{sub_name}/{sub_name}")
    slate = pl.read_parquet(check_unsealed(base_dir / "scored_slate.parquet"), columns=["qid", "ik14"]).with_columns(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    pm = _load_per_model_npz(check_unsealed(base_dir / "per_model.npz"))
    if (v28_dir / f"{sub_name}/per_model.npz").is_file():
        v28_sl = pl.read_parquet(check_unsealed(v28_dir / f"{sub_name}/scored_slate.parquet"), columns=["qid", "ik14"]).with_columns(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        v28_pm = _load_per_model_npz(check_unsealed(v28_dir / f"{sub_name}/per_model.npz"))
        if v28_sl.equals(slate):
            pm.update(v28_pm)
        else:
            for nm, d in v28_pm.items():
                tmp = v28_sl.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in d.items()])
                al = slate.join(tmp, on=["qid", "ik14"], how="left", maintain_order="left")
                pm[nm] = {f: al[f].fill_null(np.nan).to_numpy() for f in d}

    # Align v29 per-model arrays onto `slate` and fuse with identical `global_sd` standardization!
    sl_v29 = pl.read_parquet(slate_path, columns=["qid", "ik14"]).with_columns(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    z = np.load(npz_path)
    v29_tmp = sl_v29.with_columns(
        pl.Series("rag", z["m0__rag"].astype(np.float64)),
        pl.Series("norag", z["m0__norag"].astype(np.float64)),
        pl.Series("fwd", z["m0__fwd"].astype(np.float64)),
        pl.Series("p_absent", z["m0__p_absent"].astype(np.float64)),
    ).unique(["qid", "ik14"], keep="first")
    al_v29 = slate.join(v29_tmp, on=["qid", "ik14"], how="left", maintain_order="left")
    cov = float(al_v29["rag"].is_finite().mean())
    pm["v29_clean_live"] = {
        f: al_v29[f].fill_null(np.nan).to_numpy() for f in ("rag", "norag", "fwd", "p_absent")
    }

    qids_arr = slate["qid"].to_numpy()
    comb_base = _combine_specuni_from_per_model(pm, su_names, qids_arr)
    comb_plus = _combine_specuni_from_per_model(pm, (*su_names, "v29_clean_live"), qids_arr)

    def _to_su_df(comb: dict[str, np.ndarray]) -> pl.DataFrame:
        return (
            slate.with_columns(
                pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
                pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
                pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
                pl.Series("specuni_p_absent", comb["p_absent"], dtype=pl.Float64),
            )
            .group_by(["qid", "ik14"])
            .agg(
                pl.col("specuni_rag").max(),
                pl.col("specuni_norag").max(),
                pl.col("specuni_fwd").max(),
                pl.col("specuni_p_absent").mean(),
            )
        )

    slots_base = _attach_fh_and_specuni(base_slots, V11_CACHE / f"fh_{panel_name}.parquet", _to_su_df(comb_base))
    slots_plus = _attach_fh_and_specuni(base_slots, V11_CACHE / f"fh_{panel_name}.parquet", _to_su_df(comb_plus))

    top_b, _, _, _, km = score_common_key_bundle(slots_base, bundle, sf_w, query_meta=qmeta, key_map=km, workers=workers)
    top_p, _, _, _, km = score_common_key_bundle(slots_plus, bundle, sf_w, query_meta=qmeta, key_map=km, workers=workers)
    rr_b, _, _ = eval_issued_rr(top_b, owners, km, workers=workers)
    rr_p, _, _ = eval_issued_rr(top_p, owners, km, workers=workers)
    boot = paired_family_bootstrap(rr_b, rr_p, owners["family"].to_numpy(), draws=5000, seed=20261203)
    return {
        "available": True,
        "v29_row_coverage": round(cov, 4),
        "mrr_base": round(float(rr_b.mean()), 5),
        "mrr_plus_v29": round(float(rr_p.mean()), 5),
        "delta": round(float(boot["delta"]), 5),
        "ci_lo": round(float(boot["ci95"][0]), 5),
        "ci_hi": round(float(boot["ci95"][1]), 5),
        "rescues": int(boot["rescues"]),
        "harms": int(boot["harms"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--bundle-out", type=Path, default=_REPO_ROOT / "configs/v12_commonkey_bundle.json")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "v12_commonkey_gate_report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    scope = Scope()
    scope.__enter__()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    print("[1/5] Loading unsealed panels (W1, H1, NP500, SwapGuard; ZERO H2)...", flush=True)
    w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
    h1_base = load_h1_panel(DATA, include_archived_plugins=False)
    np_base = load_np500_panel(DATA, include_archived_plugins=False)
    np_strata = _load_np500_strata(np_base.owners)

    e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
    e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
    sg_e2e_r_p = e2e_sg_r if e2e_sg_r.is_file() else (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table-k64.parquet")
    sg_e2e_p_p = e2e_sg_p if e2e_sg_p.is_file() else (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table_perm-k64.parquet")
    sg_right_base, sg_perm_base, _ = load_swapguard_tables(
        DATA,
        extra_right_plugins=[
            EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
            EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
            EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
            EnginePlugin("e2e_v2", (sg_e2e_r_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
        ],
        extra_perm_plugins=[
            EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
            EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
            EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
            EnginePlugin("e2e_v2", (sg_e2e_p_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
        ],
    )
    sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
    sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
    sg_right_base = sg_right_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left")
    sg_perm_base = sg_perm_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left")

    w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
    h1_qmeta = _extract_query_meta_h1_np(
        DATA / "tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1/queries.parquet",
        DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
    )
    np_qmeta = _extract_query_meta_h1_np(
        DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
        DATA / "bench/np-series/input-v1/input/spectra_store",
    )

    km: dict[str, str] = {}

    # --- Baseline A: Deployed v8-release (0.526 LB) ---
    print("[2/5] Evaluating baselines: v8-release (0.526 LB) & v11-Unify...", flush=True)
    v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
    w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
    w1_v8_aligned = w1_base.owners.select("qid").join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")
    rr_w1_v8 = w1_v8_aligned["candidate_rr"].to_numpy().astype(np.float64)

    h1_v8_panel = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
    np_v8_panel = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
    for _p in (h1_v8_panel, np_v8_panel):
        drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
        if drop_v8:
            _p.slots = _p.slots.drop(drop_v8)
    h1_sc_v8, _ = score_bundle(h1_v8_panel.slots, v8_bundle, sf_w, arm="arm2")
    top_h1_v8, km = issue_top25_from_scores(h1_v8_panel.slots, h1_sc_v8, km, workers=args.workers)
    rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_v8_panel.owners, km, workers=args.workers)

    np_sc_v8, _ = score_bundle(np_v8_panel.slots, v8_bundle, sf_w, arm="arm2")
    top_np_v8, km = issue_top25_from_scores(np_v8_panel.slots, np_sc_v8, km, workers=args.workers)
    rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_v8_panel.owners, km, workers=args.workers)
    bmg_v8 = compute_bmg_scalar(
        w1_rr=rr_w1_v8, w1_owners=w1_base.owners, h1_rr=rr_h1_v8, np500_rr=rr_np_v8, protocol_meta=proto, cfg=bcfg
    )
    del h1_v8_panel, np_v8_panel
    gc.collect()

    # Attach v11 plugins once for all v11 & v12 runs
    w1_plug, _ = apply_plugins(w1_base.slots, _v11_plugins(V11_CACHE, "w1"))
    h1_plug, _ = apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))
    np_plug, _ = apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))

    # --- Baseline B: STRICT 5-fold OOF v11-Unify (`cf_e2ev2_v28_hyb_d90`) + pi_bias-shifted controls ---
    v11_bundle = load_bundle(check_unsealed(MAIN_ROOT / "configs/v11_unify_bundle.json"))
    phys_model = v11_bundle.pure_physics
    w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

    v28_dir = V11_CACHE / "su1m_v28"
    w1_v11 = _attach_fh_and_specuni(w1_plug, V11_CACHE / "fh_w1.parquet", _load_specuni_panel_df(V11_CACHE, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
    h1_v11 = _attach_fh_and_specuni(h1_plug, V11_CACHE / "fh_h1.parquet", _load_specuni_panel_df(V11_CACHE, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
    np_v11 = _attach_fh_and_specuni(np_plug, V11_CACHE / "fh_np500.parquet", _load_specuni_panel_df(V11_CACHE, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
    w1_v11_truth, km = _build_truth_mask(w1_v11, w1_base.owners, km, args.workers)
    v11_row_folds = np.array([q_to_fold[int(q)] for q in w1_v11["qid"].to_list()], dtype=np.int32)

    # Fit v11 strictly inside each of the exact same 5 family-grouped folds for true OOF-vs-OOF parity!
    v11_fold_bundles: list[UnifiedBundle] = []
    sc_w1_v11 = np.full(w1_v11.height, np.nan, dtype=np.float64)
    v11_a2_cfg = v11_bundle.arm2_cross_channel
    for f in range(5):
        tr_r = v11_row_folds != f
        va_r = v11_row_folds == f
        tr_slots = w1_v11.filter(pl.Series(tr_r))
        va_slots = w1_v11.filter(pl.Series(va_r))
        tr_owners = w1_base.owners.filter(pl.Series(w1_folds != f))
        a1_v11_f = Arm1WithinFormulaModel.fit(
            tr_slots,
            w1_v11_truth[tr_r],
            tr_owners,
            physics_model=phys_model,
            slotfill_weights=sf_w,
            extra_plugin_cols=v11_bundle.arm1_within_formula.extra_plugin_cols,
            l2=0.05,
            l2_gate=0.10,
            use_class_weights=True,
            fit_hyp_upgrade=True,
            cross_formula_member=True,
            additive_phys=True,
            score_written_hyp_phys=True,
            null_safe_f0=True,
            fit_hyp_fh=True,
        )
        mod_tr, sc1b_tr, hm_tr, _ = a1_v11_f.apply_to_slots(tr_slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
        a2_v11_f = Arm2CrossChannelInterleave.fit(
            mod_tr,
            sc1b_tr,
            hm_tr,
            w1_v11_truth[tr_r],
            tr_owners,
            pi_feature_names=v11_a2_cfg.pi_feature_names,
            anchor_col=v11_a2_cfg.anchor_col,
            member_gap_col=v11_a2_cfg.member_gap_col,
            top_k_sd=v11_a2_cfg.top_k_sd,
            use_post_slotfill_h1_rel=v11_a2_cfg.use_post_slotfill_h1_rel,
            c3_absence_damping=0.90,
        )
        b_f = UnifiedBundle("v11-oof-fold", phys_model, a1_v11_f, a2_v11_f, str(SLOT_WEIGHTS_REL))
        v11_fold_bundles.append(b_f)
        sc_va, _ = score_bundle(va_slots, b_f, sf_w, arm="arm2")
        sc_w1_v11[va_r] = sc_va

    sc_h1_v11, _ = score_bundle(h1_v11, v11_bundle, sf_w, arm="arm2")
    sc_np_v11, _ = score_bundle(np_v11, v11_bundle, sf_w, arm="arm2")
    top_w1_v11, km = issue_top25_from_scores(w1_v11, sc_w1_v11, km, workers=args.workers)
    top_h1_v11, km = issue_top25_from_scores(h1_v11, sc_h1_v11, km, workers=args.workers)
    top_np_v11, km = issue_top25_from_scores(np_v11, sc_np_v11, km, workers=args.workers)
    rr_w1_v11, _, km = eval_issued_rr(top_w1_v11, w1_base.owners, km, workers=args.workers)
    rr_h1_v11, _, km = eval_issued_rr(top_h1_v11, h1_base.owners, km, workers=args.workers)
    rr_np_v11, _, km = eval_issued_rr(top_np_v11, np_base.owners, km, workers=args.workers)
    bmg_v11 = compute_bmg_scalar(
        w1_rr=rr_w1_v11, w1_owners=w1_base.owners, h1_rr=rr_h1_v11, np500_rr=rr_np_v11, protocol_meta=proto, cfg=bcfg
    )
    # Exact v11 H1 pi > 0.5
    mod_h1_v11, sc1b_h1_v11, hm_h1_v11, _ = v11_bundle.arm1_within_formula.apply_to_slots(
        h1_v11, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
    )
    _, q_pi_h1_v11 = v11_bundle.arm2_cross_channel.score(mod_h1_v11, sc1b_h1_v11, hm_h1_v11)
    v11_h1_pi_gt50 = float((q_pi_h1_v11["pi"].to_numpy() > 0.5).mean())

    # Operating-point matched v11 controls (pi_bias shifted by -1.5, -2.0) to separate Pareto gain from threshold shift!
    v11_shifted_controls: dict[str, dict] = {}
    for delta_pi in (-1.5, -2.0):
        sc_w_sh = np.full(w1_v11.height, np.nan, dtype=np.float64)
        for f in range(5):
            va_r = v11_row_folds == f
            b_sh = replace(
                v11_fold_bundles[f],
                arm2_cross_channel=replace(v11_fold_bundles[f].arm2_cross_channel, pi_bias=v11_fold_bundles[f].arm2_cross_channel.pi_bias + delta_pi),
            )
            sc_w_sh[va_r], _ = score_bundle(w1_v11.filter(pl.Series(va_r)), b_sh, sf_w, arm="arm2")
        b_full_sh = replace(
            v11_bundle,
            arm2_cross_channel=replace(v11_bundle.arm2_cross_channel, pi_bias=v11_bundle.arm2_cross_channel.pi_bias + delta_pi),
        )
        sc_h_sh, _ = score_bundle(h1_v11, b_full_sh, sf_w, arm="arm2")
        sc_n_sh, _ = score_bundle(np_v11, b_full_sh, sf_w, arm="arm2")
        tw, km = issue_top25_from_scores(w1_v11, sc_w_sh, km, workers=args.workers)
        th, km = issue_top25_from_scores(h1_v11, sc_h_sh, km, workers=args.workers)
        tn, km = issue_top25_from_scores(np_v11, sc_n_sh, km, workers=args.workers)
        rw_s, _, km = eval_issued_rr(tw, w1_base.owners, km, workers=args.workers)
        rh_s, _, km = eval_issued_rr(th, h1_base.owners, km, workers=args.workers)
        rn_s, _, km = eval_issued_rr(tn, np_base.owners, km, workers=args.workers)
        _, qp_h_sh = b_full_sh.arm2_cross_channel.score(mod_h1_v11, sc1b_h1_v11, hm_h1_v11)
        bmg_sh = compute_bmg_scalar(w1_rr=rw_s, w1_owners=w1_base.owners, h1_rr=rh_s, np500_rr=rn_s, protocol_meta=proto, cfg=bcfg)
        bmg_sh["h1_pi_gt50"] = round(float((qp_h_sh["pi"].to_numpy() > 0.5).mean()), 4)
        v11_shifted_controls[f"v11_pi_shift_{delta_pi:+.1f}"] = bmg_sh
        print(
            f"  v11 (pi{delta_pi:+.1f}) : BMG={bmg_sh['bmg']:.5f} EnvNP={bmg_sh['w1_envnp']:.5f} "
            f"C1={bmg_sh['w1_c1']:.5f} C2={bmg_sh['w1_c2']:.5f} C3np={bmg_sh['w1_c3_np']:.5f} | "
            f"H1={bmg_sh['h1']:.5f} (pi>0.5={bmg_sh['h1_pi_gt50']:.3f}) | NP500={bmg_sh['np500']:.5f}",
            flush=True,
        )

    print(
        f"  v8-release : BMG={bmg_v8['bmg']:.5f} EnvNP={bmg_v8['w1_envnp']:.5f} "
        f"C1={bmg_v8['w1_c1']:.5f} C2={bmg_v8['w1_c2']:.5f} C3np={bmg_v8['w1_c3_np']:.5f} | "
        f"H1={bmg_v8['h1']:.5f} | NP500={bmg_v8['np500']:.5f}",
        flush=True,
    )
    print(
        f"  v11-OOF    : BMG={bmg_v11['bmg']:.5f} EnvNP={bmg_v11['w1_envnp']:.5f} "
        f"C1={bmg_v11['w1_c1']:.5f} C2={bmg_v11['w1_c2']:.5f} C3np={bmg_v11['w1_c3_np']:.5f} | "
        f"H1={bmg_v11['h1']:.5f} (pi>0.5={v11_h1_pi_gt50:.3f}) | NP500={bmg_v11['np500']:.5f}",
        flush=True,
    )
    del w1_v11, h1_v11, np_v11, mod_h1_v11, v11_fold_bundles
    gc.collect()

    arms: list[CommonKeyArmSpec] = [
        CommonKeyArmSpec(
            name="v12_ck_5m_v28_c3_12",
            desc="Common-Key Bayesian Posterior (5m+v28 apples-to-apples with v11, strict 5-fold OOF, c3_slate=0.12)",
            specuni_tag="5m_v28",
            c3_slate_prior=0.12,
        ),
        CommonKeyArmSpec(
            name="v12_ck_7m_c3_12",
            desc="Common-Key Bayesian Posterior (SEv2-7m, strict 5-fold OOF, c3_slate=0.12)",
            specuni_tag="7m",
            c3_slate_prior=0.12,
        ),
        CommonKeyArmSpec(
            name="v12_ck_7m_c3_13",
            desc="Common-Key Bayesian Posterior (SEv2-7m, strict 5-fold OOF, c3_slate=0.13 sensitivity)",
            specuni_tag="7m",
            c3_slate_prior=0.13,
        ),
    ]

    su_map = {"5m_v28": SEV2_5M_V28_NAMES, "7m": SEV2_7M_NAMES}
    results: dict[str, dict] = {}
    bundles: dict[str, CommonKeyBundle] = {}
    sg_cache: dict[str, dict] = {}

    print("[3/5] Running STRICT 5-fold family-grouped OOF CV on W1 + zero-shot H1/NP500/SwapGuard...", flush=True)
    for su_tag in ("5m_v28", "7m"):
        tag_arms = [a for a in arms if a.specuni_tag == su_tag]
        if not tag_arms:
            continue
        su_names = su_map[su_tag]
        print(f"\n--- SpecUni ensemble: {su_tag} ({len(su_names)} models) ---", flush=True)

        # SwapGuard evaluation on route-blind PurePhysicsModel
        sg_su_r = _load_swapguard_specuni(V11_CACHE, "right", specuni_tag=su_tag, v28_dir=v28_dir)
        sg_su_p = _load_swapguard_specuni(V11_CACHE, "perm", specuni_tag=su_tag, v28_dir=v28_dir)
        sg_r = sg_right_base.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_perm_base.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_res = _eval_swapguard(phys_model, sg_r, sg_p)
        sg_cache[su_tag] = sg_res
        print(
            f"  SwapGuard ({su_tag}): right={sg_res['right_mrr']:.5f} perm={sg_res['perm_mrr']:.5f} "
            f"med_rho={sg_res['median_rho']:.4f} PASS={sg_res['gate_pass']}",
            flush=True,
        )

        # Attach FH + SpecUni & deduplicate to ONE row per unique (qid, metric_key)
        w1_s = _attach_fh_and_specuni(w1_plug, V11_CACHE / "fh_w1.parquet", _load_specuni_panel_df(V11_CACHE, "w1", su_names, v28_dir=v28_dir))
        h1_s = _attach_fh_and_specuni(h1_plug, V11_CACHE / "fh_h1.parquet", _load_specuni_panel_df(V11_CACHE, "h1", su_names, v28_dir=v28_dir))
        np_s = _attach_fh_and_specuni(np_plug, V11_CACHE / "fh_np500.parquet", _load_specuni_panel_df(V11_CACHE, "np500", su_names, v28_dir=v28_dir))

        w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
        h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
        np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
        w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, args.workers)
        row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)

        # Fit Arm1 & route tables cleanly per unique (w_phys_wf, hyp_phys_wf, w_fh_member) spec tuple!
        spec_key_cache: dict[tuple[float, float, float], tuple] = {}
        for spec in tag_arms:
            sk = (spec.w_phys_wf, spec.hyp_phys_wf, spec.w_fh_member)
            if sk not in spec_key_cache:
                fold_arm1: list[Arm1WithinFormulaModel] = []
                fold_tables: list[tuple[pl.DataFrame, dict[str, np.ndarray], pl.DataFrame, dict[str, np.ndarray]]] = []
                for f in range(5):
                    tr_q = w1_folds != f
                    tr_r = row_folds != f
                    va_r = row_folds == f
                    tr_slots = w1_c.filter(pl.Series(tr_r))
                    va_slots = w1_c.filter(pl.Series(va_r))
                    tr_owners = w1_base.owners.filter(pl.Series(tr_q))
                    a1_f = _fit_arm1_wf(
                        tr_slots, w1_truth[tr_r], tr_owners, phys_model, sf_w,
                        w_phys_wf=spec.w_phys_wf, hyp_phys_wf=spec.hyp_phys_wf,
                    )
                    fold_arm1.append(a1_f)
                    q_tr, r_tr, _ = _compute_route_tables(
                        tr_slots, a1_f, sf_w, query_meta=w1_qmeta,
                        w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m),
                    )
                    q_va, r_va, _ = _compute_route_tables(
                        va_slots, a1_f, sf_w, query_meta=w1_qmeta,
                        w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m),
                    )
                    fold_tables.append((q_tr, r_tr, q_va, r_va))

                a1_full = _fit_arm1_wf(
                    w1_c, w1_truth, w1_base.owners, phys_model, sf_w,
                    w_phys_wf=spec.w_phys_wf, hyp_phys_wf=spec.hyp_phys_wf,
                )
                print(
                    f"  Arm1-wf full ({su_tag}, sk={sk}): w_phys={a1_full.w_phys:.3f} hyp_phys={a1_full.hyp_phys_weight:.3f} "
                    f"w_s2_gap_z={a1_full.w_s2_gap_z:.3f} w_c2=[{a1_full.w_c2_lo:.3f},{a1_full.w_c2_hi:.3f}] "
                    f"w_phys_q={a1_full.w_phys_q:.3f} w_fh_m={a1_full.w_fh_m:.3f} c1_w={a1_full.extra_plugin_weights}",
                    flush=True,
                )
                q_w1_full, r_w1_full, _ = _compute_route_tables(
                    w1_c, a1_full, sf_w, query_meta=w1_qmeta,
                    w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
                )
                q_h1_full, r_h1_full, _ = _compute_route_tables(
                    h1_c, a1_full, sf_w, query_meta=h1_qmeta,
                    w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
                )
                q_np_full, r_np_full, _ = _compute_route_tables(
                    np_c, a1_full, sf_w, query_meta=np_qmeta,
                    w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
                )
                spec_key_cache[sk] = (fold_arm1, fold_tables, a1_full, q_w1_full, r_w1_full, q_h1_full, r_h1_full, q_np_full, r_np_full)

            fold_arm1, fold_tables, a1_full, q_w1_full, r_w1_full, q_h1_full, r_h1_full, q_np_full, r_np_full = spec_key_cache[sk]
            oof_scores = np.full(w1_c.height, -1e6, dtype=np.float64)
            oof_nov_logit = np.zeros(w1_base.owners.height, dtype=np.float64)
            oof_abs_logit = np.zeros(w1_base.owners.height, dtype=np.float64)
            oof_p_abs = np.zeros(w1_base.owners.height, dtype=np.float64)
            oof_pi_slate = np.zeros(w1_base.owners.height, dtype=np.float64)
            oof_p_out = np.zeros(w1_base.owners.height, dtype=np.float64)

            for f in range(5):
                tr_q = w1_folds != f
                va_q = w1_folds == f
                tr_r = row_folds != f
                va_r = row_folds == f
                tr_owners = w1_base.owners.filter(pl.Series(tr_q))
                va_owners = w1_base.owners.filter(pl.Series(va_q))
                va_slots = w1_c.filter(pl.Series(va_r))
                q_tr, r_tr, q_va, r_va = fold_tables[f]

                nov_f = ConformalNoveltyModel.fit(q_tr, tr_owners, protocol_meta=proto, board_cfg=bcfg)
                ck_f = CommonKeyPosteriorModel.fit_from_tables(
                    q_tr,
                    r_tr,
                    w1_truth[tr_r],
                    tr_owners,
                    nov_f,
                    protocol_meta=proto,
                    board_cfg=bcfg,
                    c3_slate_prior=spec.c3_slate_prior,
                    gamma_h_floor=spec.gamma_h_floor,
                    w_fh_member=spec.w_fh_member,
                    w_phys_q_gap=float(fold_arm1[f].w_phys_q),
                    w_fh_gap=float(fold_arm1[f].w_fh_m),
                )
                va_lp, q_va_pred = ck_f.score_from_tables(va_slots, q_va, r_va, nov_f)
                oof_scores[va_r] = va_lp
                q_va_al = va_owners.select("qid").join(
                    q_va_pred.select("qid", "novelty_logit", "abs_logit", "p_absent", "pi_slate", "p_outside_slate"),
                    on="qid",
                    how="left",
                    maintain_order="left",
                )
                oof_nov_logit[va_q] = q_va_al["novelty_logit"].fill_null(0.0).fill_nan(0.0).to_numpy()
                oof_abs_logit[va_q] = q_va_al["abs_logit"].fill_null(0.0).fill_nan(0.0).to_numpy()
                oof_p_abs[va_q] = q_va_al["p_absent"].fill_null(0.25).fill_nan(0.25).to_numpy()
                oof_pi_slate[va_q] = q_va_al["pi_slate"].fill_null(0.12).fill_nan(0.12).to_numpy()
                oof_p_out[va_q] = q_va_al["p_outside_slate"].fill_null(0.20).fill_nan(0.20).to_numpy()

            # Fit full W1 bundle for zero-shot H1 & NP500 evaluation + serialization
            nov_full = ConformalNoveltyModel.fit(q_w1_full, w1_base.owners, protocol_meta=proto, board_cfg=bcfg)
            ck_full = CommonKeyPosteriorModel.fit_from_tables(
                q_w1_full,
                r_w1_full,
                w1_truth,
                w1_base.owners,
                nov_full,
                protocol_meta=proto,
                board_cfg=bcfg,
                c3_slate_prior=spec.c3_slate_prior,
                gamma_h_floor=spec.gamma_h_floor,
                w_fh_member=spec.w_fh_member,
                w_phys_q_gap=float(a1_full.w_phys_q),
                w_fh_gap=float(a1_full.w_fh_m),
            )
            bundle = CommonKeyBundle(
                version=f"v12-commonkey-{spec.name}",
                pure_physics=phys_model,
                arm1_within_formula=a1_full,
                novelty_model=nov_full,
                common_key_posterior=ck_full,
                slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
            )
            bundles[spec.name] = bundle

            # Issue top-25 strictly from OOF scores on W1, zero-shot on H1 & NP500
            top_w1, km = issue_top25_from_scores(w1_c, oof_scores, km, workers=args.workers)
            sc_h1, q_h1_pred = ck_full.score_from_tables(h1_c, q_h1_full, r_h1_full, nov_full)
            sc_np, q_np_pred = ck_full.score_from_tables(np_c, q_np_full, r_np_full, nov_full)
            top_h1, km = issue_top25_from_scores(h1_c, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_c, sc_np, km, workers=args.workers)

            rr_w1, _, _ = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
            rr_h1, _, _ = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_np, _, _ = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)

            # Full Board-Matched Gate evaluation vs v8-release and vs v11-Unify (5,000 bootstraps!)
            gate_vs_v11 = evaluate_board_matched_gate(
                w1_rr=rr_w1,
                w1_owners=w1_base.owners,
                h1_rr=rr_h1,
                h1_owners=h1_base.owners,
                np500_rr=rr_np,
                np500_owners=np_base.owners,
                swapguard=sg_res,
                baseline={"w1": rr_w1_v11, "h1": rr_h1_v11, "np500": rr_np_v11},
                protocol_meta=proto,
                cfg=bcfg,
                draws=args.n_boot,
            )
            gate_vs_v8 = evaluate_board_matched_gate(
                w1_rr=rr_w1,
                w1_owners=w1_base.owners,
                h1_rr=rr_h1,
                h1_owners=h1_base.owners,
                np500_rr=rr_np,
                np500_owners=np_base.owners,
                swapguard=sg_res,
                baseline={"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
                protocol_meta=proto,
                cfg=bcfg,
                draws=args.n_boot,
            )

            # Novelty & Absence AUCs (strictly OOF on W1, zero-shot on H1 & NP500!)
            c3_np_m = ((w1_base.owners["cls"] == "C3") & (w1_base.owners["pool"] == "np")).to_numpy()
            c3_npp_m = ((w1_base.owners["cls"] == "C3") & (w1_base.owners["pool"] != "e180")).to_numpy()
            c2_npp_m = ((w1_base.owners["cls"] == "C2") & (w1_base.owners["pool"] != "e180")).to_numpy()
            h1_al = h1_base.owners.select("qid").join(
                q_h1_pred.select("qid", "novelty_logit", "abs_logit", "p_absent", "pi_slate", "p_outside_slate"),
                on="qid", how="left", maintain_order="left",
            )
            np_al = np_base.owners.select("qid").join(
                q_np_pred.select("qid", "novelty_logit", "abs_logit", "p_absent", "pi_slate", "p_outside_slate"),
                on="qid", how="left", maintain_order="left",
            )

            conformal_aucs = _compute_novelty_aucs(
                oof_nov_logit,
                h1_al["novelty_logit"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                np_al["novelty_logit"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                c3_np_m,
                c3_npp_m,
                c2_npp_m,
            )
            full_abs_aucs = _compute_novelty_aucs(
                oof_abs_logit,
                h1_al["abs_logit"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                np_al["abs_logit"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                c3_np_m,
                c3_npp_m,
                c2_npp_m,
            )

            h1_pi_slate_gt50 = float((h1_al["pi_slate"].fill_null(0.0).fill_nan(0.0).to_numpy() > 0.5).mean())
            h1_p_abs_gt50 = float((h1_al["p_absent"].fill_null(0.0).fill_nan(0.0).to_numpy() > 0.5).mean())
            np_pi_slate_gt50 = float((np_al["pi_slate"].fill_null(0.0).fill_nan(0.0).to_numpy() > 0.5).mean())

            # NP500 strata breakdown
            np_strata_out: dict[str, dict[str, float]] = {}
            for sname, smask in np_strata.items():
                if int(smask.sum()) == 0:
                    continue
                np_strata_out[sname] = {
                    "n": int(smask.sum()),
                    "v8": round(float(rr_np_v8[smask].mean()), 5),
                    "v11": round(float(rr_np_v11[smask].mean()), 5),
                    "v12": round(float(rr_np[smask].mean()), 5),
                    "delta_vs_v11": round(float(rr_np[smask].mean() - rr_np_v11[smask].mean()), 5),
                }

            sc = gate_vs_v11["scalars"]
            gates = _check_kill_gates(sc, bmg_v11["bmg"], bmg_v8["w1_c1"], sg_res, h1_pi_slate_gt50, v11_h1_pi_gt50)

            results[spec.name] = {
                "desc": spec.desc,
                "specuni_tag": su_tag,
                "c3_slate_prior": spec.c3_slate_prior,
                "scalars": {k: float(v) for k, v in sc.items()},
                "paired_vs_v11": gate_vs_v11["paired_vs_base"],
                "paired_vs_v8": gate_vs_v8["paired_vs_base"],
                "mixture_sensitivity": gate_vs_v11["sensitivity"],
                "swapguard": sg_res,
                "conformal_novelty_aucs": conformal_aucs,
                "full_p_absent_aucs": full_abs_aucs,
                "h1_pi_slate_gt50": round(h1_pi_slate_gt50, 4),
                "h1_p_absent_gt50": round(h1_p_abs_gt50, 4),
                "np500_pi_slate_gt50": round(np_pi_slate_gt50, 4),
                "p_outside_slate_medians": {
                    "w1_c1": round(float(np.median(oof_p_out[(w1_base.owners["cls"] == "C1").to_numpy()])), 4),
                    "w1_c2": round(float(np.median(oof_p_out[(w1_base.owners["cls"] == "C2").to_numpy()])), 4),
                    "w1_c3_np": round(float(np.median(oof_p_out[c3_np_m])), 4),
                    "h1": round(float(np.median(h1_al["p_outside_slate"].fill_null(0.2).fill_nan(0.2).to_numpy())), 4),
                    "np500": round(float(np.median(np_al["p_outside_slate"].fill_null(0.2).fill_nan(0.2).to_numpy())), 4),
                },
                "np500_strata": np_strata_out,
                "posterior_params": ck_full.to_dict(),
                "kill_gates": gates,
            }
            n_pass = sum(1 for k, v in gates.items() if k != "ALL_PASS" and v)
            print(
                f"  {spec.name:22s} | BMG={sc['bmg']:.5f} (d_v11={gate_vs_v11['paired_vs_base']['bmg']['delta']:+.5f}, p={gate_vs_v11['paired_vs_base']['bmg']['p_better']:.3f}) "
                f"EnvNP={sc['w1_envnp']:.5f} C1={sc['w1_c1']:.5f} C2={sc['w1_c2']:.5f} C3np={sc['w1_c3_np']:.5f} "
                f"| H1={sc['h1']:.5f} (pi>50={h1_pi_slate_gt50:.3f}) | NP500={sc['np500']:.5f} | {n_pass}/8 {'ALL_PASS' if gates['ALL_PASS'] else 'FAIL'}",
                flush=True,
            )

        del w1_s, h1_s, np_s, w1_c, h1_c, np_c, spec_key_cache
        gc.collect()

    # Select & export winner strictly among ALL_PASS arms (refuse to overwrite bundle if none pass!)
    winner_name = _select_and_export_winner(results, bundles, args.bundle_out)
    print(f"\n[4/5] Exported winner `{winner_name}` -> {args.bundle_out} (ALL_PASS={results[winner_name]['kill_gates']['ALL_PASS']})", flush=True)

    # Round-trip save/load parity check on H1
    loaded_bundle = CommonKeyBundle.load(args.bundle_out)
    win_tag = results[winner_name]["specuni_tag"]
    h1_win_s = _attach_fh_and_specuni(h1_plug, V11_CACHE / "fh_h1.parquet", _load_specuni_panel_df(V11_CACHE, "h1", su_map[win_tag], v28_dir=v28_dir))
    top_rt, sc_rt, _, diag_rt, km = score_common_key_bundle(h1_win_s, loaded_bundle, sf_w, query_meta=h1_qmeta, key_map=km, workers=args.workers)
    rr_rt, _, _ = eval_issued_rr(top_rt, h1_base.owners, km, workers=args.workers)
    rt_diff = abs(float(rr_rt.mean()) - float(results[winner_name]["scalars"]["h1"]))
    assert rt_diff < 1e-9, f"Round-trip parity mismatch: {rt_diff}"
    print(f"  Round-trip save/load H1 parity verified: MRR={float(rr_rt.mean()):.5f} (diff={rt_diff:.2e}, dup={diag_rt['dup_metric_key_qids']}, nan={diag_rt['nan_count']})", flush=True)

    # Zero-shot SpecUni v29 diagnostic delta on H1 & NP500
    print("[5/5] Measuring zero-shot SpecUni v29 delta on H1 & NP500 (frozen v12 bundle)...", flush=True)
    v29_h1 = _eval_v29_zeroshot_delta("h1", h1_plug, h1_base.owners, h1_qmeta, loaded_bundle, sf_w, su_map[win_tag], v28_dir, km, args.workers)
    v29_np = _eval_v29_zeroshot_delta("np500", np_plug, np_base.owners, np_qmeta, loaded_bundle, sf_w, su_map[win_tag], v28_dir, km, args.workers)
    print(f"  v29 zero-shot delta ({win_tag} -> +v29): H1 {v29_h1} | NP500 {v29_np}", flush=True)

    elapsed = time.perf_counter() - t0
    scope.__exit__(None, None, None)
    scope_rep = scope.report()
    report = {
        "winner": winner_name,
        "bundle_path": str(args.bundle_out),
        "baselines": {
            "v8_release": {k: round(float(v), 5) for k, v in bmg_v8.items()},
            "v11_unify_oof": {
                **{k: round(float(v), 5) for k, v in bmg_v11.items()},
                "h1_pi_gt50": round(v11_h1_pi_gt50, 4),
            },
            **v11_shifted_controls,
        },
        "arms": results,
        "v29_zeroshot_delta": {"h1": v29_h1, "np500": v29_np},
        "roundtrip_h1_parity": {"mrr": round(float(rr_rt.mean()), 5), "abs_diff": rt_diff, "diag": diag_rt},
        "compute": {
            "wall_s": round(elapsed, 2),
            "scope": scope_rep,
        },
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full gate report -> {args.out_json} (wall={elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
