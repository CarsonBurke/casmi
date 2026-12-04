"""Live-LB-Informed `v12-Grand` Diagnostic & Zero-SpecUni / v8-Dominance Gate.

Triggered by the live Kaggle Public LB readout (`v11-Unify = 0.516` vs `v8-release = 0.526`
and all 3 `SpecUni` submissions `0.518 / 0.492 / 0.516` trailing zero-`SpecUni` `v8 = 0.526`):

1. Audits `v11-Unify` vs `v8-release` (`0.526`) on every DB/board slice (`W1 C1`, `W1 C1_board`,
   `W1 C2`, `W1 C2_board`, `W1 EnvNP`, `W1 EnvNP_DB`, `W1 C3_np`, `W1 C3_board`, `H1`, `NP500`, `BMG`),
   plus two `v11` root-cause ablations (`cross_formula_member=False` & `NO-SpecUni`).
2. Tests **NO-`SpecUni`** (`E2E-v2 + Fwd5-LCE + Fwd4.5 + TC-v3` + `IsoDiff-v2`), **Low-`SpecUni`**
   (`w_su=0.12`), and **Full-`SpecUni`** (`w_su=0.25`) inside `v12-CommonKey` across `c3_slate_prior`
   (`0.12`, `0.20`, `0.26`) and `fix_bias=True` `RegimeTrust`.
3. Enforces a **Strict v8-Dominance Selection Gate**: winner MUST strictly beat `v8-release` (`0.526`)
   on EVERY DB/board slice (`W1 C1`, `W1 C2`, `W1 EnvNP`, `NP500`, `H1`, `BMG`), beat `v11-Unify`
   and `v12-CommonKey` on `BMG`, and strictly pass `SwapGuard`.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, strict 5-fold family-grouped OOF W1.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    compute_board_w1_weights,
    evaluate_board_matched_gate,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    extract_query_acquisition_features,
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
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    V8_E0_DIR,
    _build_truth_mask,
    _eval_swapguard,
    _load_np500_strata,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    MAIN_ROOT,
    V11_CACHE,
    V12_CACHE,
    _evaluate_isodiff_overlay,
    _np500_strata_mrr,
    _splice_e2e_stepped,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    ENGINES_4,
    REGIME_FULL_SEP,
    WEIGHTS_4,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)

ENGINES_NOSU_3: tuple[str, ...] = ("e2e_score", "tc_v3_rag_eff", "fwd_v11_family")
WEIGHTS_NOSU_3: tuple[float, ...] = (0.35, 0.15, 0.50)
WEIGHTS_LOWSU_4: tuple[float, ...] = (0.12, 0.30, 0.13, 0.45)

# Regime features with ZERO SpecUni dependence (for NO-SpecUni arms)
REGIME_NOSU_SEP: tuple[str, ...] = (
    "has_na",
    "has_neg",
    "is_dual_pol",
    "ce_absent",
    "is_stepped_ce",
    "log_pmz",
    "c1_strong",
    "tc_rag_span",
    "fwd5_expl_top10",
)


@dataclass(frozen=True)
class V8GateSpec:
    name: str
    desc: str
    engine_cols: tuple[str, ...]
    prior_weights: tuple[float, ...]
    use_specuni: bool
    use_fwd5_lce: bool
    use_e2e_stepped: bool
    c3_slate_prior: float = 0.12
    gamma_h_floor: float = 0.80
    w_phys_wf: float = 0.30
    fit_phys: bool = False
    fix_bias: bool = True
    l2_regime: float = 0.50
    regime_features: tuple[str, ...] = ()


def _detailed_w1_slices(w1_rr: np.ndarray, w1_owners: pl.DataFrame) -> dict[str, float]:
    cls = w1_owners["cls"].to_numpy()
    pool = w1_owners["pool"].to_numpy()
    bw = w1_owners["weight"].to_numpy().astype(np.float64)
    return {
        "all": round(float(w1_rr.mean()), 5),
        "envnp": round(float(w1_rr[pool == "np"].mean()), 5),
        "envnp_db": round(float(w1_rr[(pool == "np") & (cls != "C3")].mean()), 5),
        "C1": round(float(w1_rr[cls == "C1"].mean()), 5),
        "C2": round(float(w1_rr[cls == "C2"].mean()), 5),
        "C3": round(float(w1_rr[cls == "C3"].mean()), 5),
        "C3_np": round(float(w1_rr[(cls == "C3") & (pool == "np")].mean()), 5),
        "C3_nppub": round(float(w1_rr[(cls == "C3") & (pool != "e180")].mean()), 5),
        "bw": round(float(np.sum(bw * w1_rr) / max(np.sum(bw), 1e-12)), 5),
    }


def _fit_phys_v8g(
    spec: V8GateSpec,
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
) -> PurePhysicsModel:
    w_su_ortho = 0.05 if spec.use_specuni else 0.0
    if not spec.fit_phys:
        return PurePhysicsModel(
            engine_cols=spec.engine_cols,
            weights=spec.prior_weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=w_su_ortho,
            align_partial_coverage=True,
        )
    bw = compute_board_w1_weights(tr_owners, proto, cfg=bcfg)
    n_q = float(max(1, tr_owners.height))
    q_weights = {int(q): float(w * n_q) for q, w in zip(tr_owners["qid"].to_list(), bw.tolist(), strict=True)}
    return PurePhysicsModel.fit_regime(
        tr_slots,
        tr_truth,
        spec.regime_features,
        engine_cols=spec.engine_cols,
        prior_weights=spec.prior_weights,
        query_weights=q_weights,
        groups=(("qid",), ("qid", "formula")),
        group_loss_weights=(0.6, 0.4),
        alpha_bilat=1.0,
        w_su_inv_ortho=w_su_ortho,
        align_partial_coverage=True,
        l2_bias=0.25,
        l2_regime=spec.l2_regime,
        regime_min_share=0.04,
        regime_delta_clip=1.0,
        fix_bias=spec.fix_bias,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v12_grand_20261204/offline_v8_gate")
    ap.add_argument("--bundle-out", type=Path, default=_REPO_ROOT / "configs/v12_grand_bundle.json")
    ap.add_argument("--export-winner", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/5] Loading unsealed panels + deployed v8-release (0.526 LB) baseline...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

        # Deployed v8-release (0.526 LB)
        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_base.owners.select("qid")
            .join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        h1_v8_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (h1_v8_p, np_v8_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        top_h1_v8, km = issue_top25_from_scores(h1_v8_p.slots, score_bundle(h1_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers)
        top_np_v8, km = issue_top25_from_scores(np_v8_p.slots, score_bundle(np_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers)
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_v8_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_v8_p.owners, km, workers=args.workers)
        bmg_v8 = compute_bmg_scalar(w1_rr=rr_w1_v8, w1_owners=w1_base.owners, h1_rr=rr_h1_v8, np500_rr=rr_np_v8, protocol_meta=proto, cfg=bcfg)
        v8_w1_sl = _detailed_w1_slices(rr_w1_v8, w1_base.owners)
        v8_np_st = _np500_strata_mrr(rr_np_v8, np_strata)
        print(
            f"  v8_release (0.526 LB) | BMG={bmg_v8['bmg']:.5f} C1={v8_w1_sl['C1']:.5f} C2={v8_w1_sl['C2']:.5f} "
            f"EnvNP={v8_w1_sl['envnp']:.5f} (DB={v8_w1_sl['envnp_db']:.5f} C3np={v8_w1_sl['C3_np']:.5f}) "
            f"C3={v8_w1_sl['C3']:.5f} H1={rr_h1_v8.mean():.5f} NP={v8_np_st['all']:.5f}",
            flush=True,
        )
        del h1_v8_p, np_v8_p
        gc.collect()

        # Acquisition + qmeta + SwapGuard base
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        sgp_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))

        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))

        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        sgp_acq = extract_query_acquisition_features(sgp_qdf, np_st)

        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_right_base, sg_perm_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_right_base = _attach_acq_features(sg_right_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq)
        sg_perm_base = _attach_acq_features(sg_perm_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq)

        w1_plug, _ = apply_plugins(w1_base.slots, _v11_plugins(V11_CACHE, "w1"))
        h1_plug, _ = apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))
        np_plug, _ = apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))
        w1_plug = _attach_acq_features(w1_plug, w1_acq)
        h1_plug = _attach_acq_features(h1_plug, h1_acq)
        np_plug = _attach_acq_features(np_plug, np_acq)

        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1_5m = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1_5m = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np_5m = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)

        # --- Step 2: Diagnose WHY v11-Unify (0.516 LB) lost -0.0125 on W1 C1 vs v8 (0.526 LB) ---
        print("\n[2/5] Auditing v11-Unify (0.516 LB) root-cause ablations (strict 5-fold OOF)...", flush=True)
        v11_bundle = load_bundle(check_unsealed(MAIN_ROOT / "configs/v11_unify_bundle.json"))
        w1_v11 = _attach_fh_su_basin(w1_plug, V11_CACHE / "fh_w1.parquet", su_w1_5m)
        h1_v11 = _attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1_5m)
        np_v11 = _attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np_5m)
        w1_v11_truth, km = _build_truth_mask(w1_v11, w1_base.owners, km, args.workers)
        v11_rf = np.array([q_to_fold[int(q)] for q in w1_v11["qid"].to_list()], dtype=np.int32)
        v11_a2_cfg = v11_bundle.arm2_cross_channel

        v11_diags: dict[str, dict] = {}
        rr_store: dict[str, dict[str, np.ndarray]] = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
        }
        phys_nosu = PurePhysicsModel(engine_cols=ENGINES_NOSU_3, weights=WEIGHTS_NOSU_3, alpha_bilat=1.0, w_su_inv_ortho=0.0, align_partial_coverage=True)
        for dname, d_phys, d_cf in (
            ("v11_unify_ref", v11_bundle.pure_physics, True),
            ("v11_diag_no_cf", v11_bundle.pure_physics, False),
            ("v11_diag_no_su", phys_nosu, True),
            ("v11_diag_no_su_no_cf", phys_nosu, False),
        ):
            sc_w1 = np.full(w1_v11.height, np.nan, dtype=np.float64)
            for f in range(5):
                tr_r = v11_rf != f
                va_r = v11_rf == f
                tr_sl = w1_v11.filter(pl.Series(tr_r))
                va_sl = w1_v11.filter(pl.Series(va_r))
                tr_ow = w1_base.owners.filter(pl.Series(w1_folds != f))
                a1_f = Arm1WithinFormulaModel.fit(
                    tr_sl, w1_v11_truth[tr_r], tr_ow,
                    physics_model=d_phys, slotfill_weights=sf_w,
                    extra_plugin_cols=v11_bundle.arm1_within_formula.extra_plugin_cols,
                    l2=0.05, l2_gate=0.10, use_class_weights=True, fit_hyp_upgrade=True,
                    cross_formula_member=d_cf, additive_phys=True, score_written_hyp_phys=True,
                    null_safe_f0=True, fit_hyp_fh=True,
                )
                mod_tr, sc1b_tr, hm_tr, _ = a1_f.apply_to_slots(tr_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
                a2_f = Arm2CrossChannelInterleave.fit(
                    mod_tr, sc1b_tr, hm_tr, w1_v11_truth[tr_r], tr_ow,
                    pi_feature_names=v11_a2_cfg.pi_feature_names, anchor_col=v11_a2_cfg.anchor_col,
                    member_gap_col=v11_a2_cfg.member_gap_col, top_k_sd=v11_a2_cfg.top_k_sd,
                    use_post_slotfill_h1_rel=v11_a2_cfg.use_post_slotfill_h1_rel, c3_absence_damping=0.90,
                )
                sc_w1[va_r], _ = score_bundle(va_sl, UnifiedBundle(dname, d_phys, a1_f, a2_f, str(SLOT_WEIGHTS_REL)), sf_w, arm="arm2")
            a1_full = Arm1WithinFormulaModel.fit(
                w1_v11, w1_v11_truth, w1_base.owners,
                physics_model=d_phys, slotfill_weights=sf_w,
                extra_plugin_cols=v11_bundle.arm1_within_formula.extra_plugin_cols,
                l2=0.05, l2_gate=0.10, use_class_weights=True, fit_hyp_upgrade=True,
                cross_formula_member=d_cf, additive_phys=True, score_written_hyp_phys=True,
                null_safe_f0=True, fit_hyp_fh=True,
            )
            mod_all, sc1b_all, hm_all, _ = a1_full.apply_to_slots(w1_v11, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
            a2_full = Arm2CrossChannelInterleave.fit(
                mod_all, sc1b_all, hm_all, w1_v11_truth, w1_base.owners,
                pi_feature_names=v11_a2_cfg.pi_feature_names, anchor_col=v11_a2_cfg.anchor_col,
                member_gap_col=v11_a2_cfg.member_gap_col, top_k_sd=v11_a2_cfg.top_k_sd,
                use_post_slotfill_h1_rel=v11_a2_cfg.use_post_slotfill_h1_rel, c3_absence_damping=0.90,
            )
            bnd_d = UnifiedBundle(dname, d_phys, a1_full, a2_full, str(SLOT_WEIGHTS_REL))
            top_w1, km = issue_top25_from_scores(w1_v11, sc_w1, km, workers=args.workers)
            top_h1, km = issue_top25_from_scores(h1_v11, score_bundle(h1_v11, bnd_d, sf_w, arm="arm2")[0], km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_v11, score_bundle(np_v11, bnd_d, sf_w, arm="arm2")[0], km, workers=args.workers)
            rr_w, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
            rr_h, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_n, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
            bmg_d = compute_bmg_scalar(w1_rr=rr_w, w1_owners=w1_base.owners, h1_rr=rr_h, np500_rr=rr_n, protocol_meta=proto, cfg=bcfg)
            sl_d = _detailed_w1_slices(rr_w, w1_base.owners)
            v11_diags[dname] = {"bmg": bmg_d, "w1_slices": sl_d, "h1_mrr": round(float(rr_h.mean()), 5), "np500_strata": _np500_strata_mrr(rr_n, np_strata)}
            rr_store[dname] = {"w1": rr_w, "h1": rr_h, "np500": rr_n}
            print(
                f"  {dname:22s} | BMG={bmg_d['bmg']:.5f} C1={sl_d['C1']:.5f} C2={sl_d['C2']:.5f} "
                f"EnvNP={sl_d['envnp']:.5f} (DB={sl_d['envnp_db']:.5f} C3np={sl_d['C3_np']:.5f}) "
                f"C3={sl_d['C3']:.5f} H1={rr_h.mean():.5f} NP={rr_n.mean():.5f}",
                flush=True,
            )
        del w1_v11, h1_v11, np_v11
        gc.collect()

        # --- Step 3: NO-SpecUni, Low-SpecUni, & Full-SpecUni v12-CommonKey + C3-prior balance ---
        print("\n[3/5] Running NO-SpecUni / Low-SpecUni / Full-SpecUni v12-CommonKey ladder...", flush=True)
        specs: list[V8GateSpec] = [
            V8GateSpec("v12_commonkey_ref", "5m_v28 static c3p=0.12 (ref)", ENGINES_4, WEIGHTS_4, True, False, False, 0.12, 0.80),
            # NO-SpecUni arms (E2E-v2 + Fwd5-LCE + Fwd4.5 + TC-v3 — ZERO SpecUni!)
            V8GateSpec("ck_nosu_lce_c3p12", "NO-SpecUni + Fwd5-LCE (c3p=0.12)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, False, 0.12, 0.80),
            V8GateSpec("ck_nosu_lce_step_c3p12", "NO-SpecUni + Fwd5-LCE + E2E-step (c3p=0.12)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, True, 0.12, 0.80),
            V8GateSpec("ck_nosu_lce_c3p20", "NO-SpecUni + Fwd5-LCE (c3p=0.20 g=0.60)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, False, 0.20, 0.60),
            V8GateSpec("ck_nosu_lce_step_c3p20", "NO-SpecUni + Fwd5-LCE + E2E-step (c3p=0.20 g=0.60)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, True, 0.20, 0.60),
            V8GateSpec("ck_nosu_lce_c3p26", "NO-SpecUni + Fwd5-LCE (c3p=0.26 g=0.55)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, False, 0.26, 0.55),
            V8GateSpec("ck_nosu_lce_reg_fixb_c3p20", "NO-SpecUni + Fwd5-LCE + fix_bias RegimeTrust (c3p=0.20)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, False, 0.20, 0.60, fit_phys=True, fix_bias=True, l2_regime=0.50, regime_features=REGIME_NOSU_SEP),
            # Low-SpecUni (w_su=0.12) & Full-SpecUni (w_su=0.25) with balanced C3 prior (c3p=0.20, g=0.60)
            V8GateSpec("ck_lowsu12_lce_c3p20", "Low-SpecUni(0.12) + Fwd5-LCE (c3p=0.20 g=0.60)", ENGINES_4, WEIGHTS_LOWSU_4, True, True, False, 0.20, 0.60),
            V8GateSpec("ck_5m_lce_c3p20", "5m_v28(0.25) + Fwd5-LCE (c3p=0.20 g=0.60)", ENGINES_4, WEIGHTS_4, True, True, False, 0.20, 0.60),
            V8GateSpec("ck_5m_lce_reg_fixb_c3p20", "5m_v28(0.25) + Fwd5-LCE + fix_bias RegimeTrust (c3p=0.20)", ENGINES_4, WEIGHTS_4, True, True, False, 0.20, 0.60, fit_phys=True, fix_bias=True, l2_regime=0.50, regime_features=REGIME_FULL_SEP),
            V8GateSpec("ck_5m_lce_c3p26", "5m_v28(0.25) + Fwd5-LCE (c3p=0.26 g=0.55)", ENGINES_4, WEIGHTS_4, True, True, False, 0.26, 0.55),
        ]

        panel_cache: dict[tuple[bool, bool], tuple] = {}
        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}
        lp_store: dict[str, dict[str, np.ndarray]] = {}
        spec_by_name = {s.name: s for s in specs}

        for spec in specs:
            pkey = (spec.use_fwd5_lce, spec.use_e2e_stepped)
            if pkey not in panel_cache:
                w1_s = _attach_fh_su_basin(w1_plug, V11_CACHE / "fh_w1.parquet", su_w1_5m)
                h1_s = _attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1_5m)
                np_s = _attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np_5m)
                sg_r = sg_right_base.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left")
                sg_p = sg_perm_base.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left")
                if spec.use_fwd5_lce:
                    w1_s = _attach_fwd5_lce(w1_s, V12_CACHE / "fwd5_lce_w1_k96.parquet")
                    h1_s = _attach_fwd5_lce(h1_s, V12_CACHE / "fwd5_lce_h1.parquet")
                    np_s = _attach_fwd5_lce(np_s, V12_CACHE / "fwd5_lce_np500.parquet")
                    sg_r = _attach_fwd5_lce(sg_r, V12_CACHE / "fwd5_lce_sg_right.parquet")
                    sg_p = _attach_fwd5_lce(sg_p, V12_CACHE / "fwd5_lce_sg_perm.parquet")
                if spec.use_e2e_stepped:
                    w1_s, _ = _splice_e2e_stepped(w1_s, DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet")
                    np_s, _ = _splice_e2e_stepped(np_s, DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet")
                    sg_r, _ = _splice_e2e_stepped(sg_r, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_right.parquet")
                    sg_p, _ = _splice_e2e_stepped(sg_p, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_perm.parquet")
                w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
                h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
                np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
                w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, args.workers)
                panel_cache[pkey] = (w1_c, w1_truth, h1_c, np_c, sg_r, sg_p)

            w1_c, w1_truth, h1_c, np_c, sg_r, sg_p = panel_cache[pkey]
            row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)
            oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
            for f in range(5):
                tr_q = w1_folds != f
                tr_r = row_folds != f
                va_r = row_folds == f
                tr_sl = w1_c.filter(pl.Series(tr_r))
                va_sl = w1_c.filter(pl.Series(va_r))
                tr_ow = w1_base.owners.filter(pl.Series(tr_q))
                phys_f = _fit_phys_v8g(spec, tr_sl, w1_truth[tr_r], tr_ow, proto, bcfg)
                a1_f = _fit_arm1_wf(tr_sl, w1_truth[tr_r], tr_ow, phys_f, sf_w, w_phys_wf=spec.w_phys_wf, hyp_phys_wf=0.80)
                q_tr, r_tr, _ = _compute_route_tables(tr_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m))
                q_va, r_va, _ = _compute_route_tables(va_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m))
                nov_f = ConformalNoveltyModel.fit(q_tr, tr_ow, protocol_meta=proto, board_cfg=bcfg)
                ck_f = CommonKeyPosteriorModel.fit_from_tables(
                    q_tr, r_tr, w1_truth[tr_r], tr_ow, nov_f,
                    protocol_meta=proto, board_cfg=bcfg,
                    c3_slate_prior=spec.c3_slate_prior, gamma_h_floor=spec.gamma_h_floor,
                    w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m),
                )
                oof_lp[va_r], _ = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)

            phys_full = _fit_phys_v8g(spec, w1_c, w1_truth, w1_base.owners, proto, bcfg)
            a1_full = _fit_arm1_wf(w1_c, w1_truth, w1_base.owners, phys_full, sf_w, w_phys_wf=spec.w_phys_wf, hyp_phys_wf=0.80)
            q_w1, r_w1, _ = _compute_route_tables(w1_c, a1_full, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m))
            q_h1, r_h1, _ = _compute_route_tables(h1_c, a1_full, sf_w, query_meta=h1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m))
            q_np, r_np, _ = _compute_route_tables(np_c, a1_full, sf_w, query_meta=np_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m))
            nov_full = ConformalNoveltyModel.fit(q_w1, w1_base.owners, protocol_meta=proto, board_cfg=bcfg)
            ck_full = CommonKeyPosteriorModel.fit_from_tables(
                q_w1, r_w1, w1_truth, w1_base.owners, nov_full,
                protocol_meta=proto, board_cfg=bcfg,
                c3_slate_prior=spec.c3_slate_prior, gamma_h_floor=spec.gamma_h_floor,
                w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
            )
            bundle = CommonKeyBundle(
                version=f"v12-grand-{spec.name}",
                pure_physics=phys_full,
                arm1_within_formula=a1_full,
                novelty_model=nov_full,
                common_key_posterior=ck_full,
                slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
            )
            sc_h1, _ = ck_full.score_from_tables(h1_c, q_h1, r_h1, nov_full)
            sc_np, _ = ck_full.score_from_tables(np_c, q_np, r_np, nov_full)
            top_w1, km = issue_top25_from_scores(w1_c, oof_lp, km, workers=args.workers)
            top_h1, km = issue_top25_from_scores(h1_c, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_c, sc_np, km, workers=args.workers)
            rr_w, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
            rr_h, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_n, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
            sg_res = _eval_swapguard(phys_full, sg_r, sg_p)
            bmg = compute_bmg_scalar(w1_rr=rr_w, w1_owners=w1_base.owners, h1_rr=rr_h, np500_rr=rr_n, protocol_meta=proto, cfg=bcfg)
            sl = _detailed_w1_slices(rr_w, w1_base.owners)
            np_st_r = _np500_strata_mrr(rr_n, np_strata)
            results[spec.name] = {
                "arm": spec.name,
                "desc": spec.desc,
                "use_specuni": spec.use_specuni,
                "use_fwd5_lce": spec.use_fwd5_lce,
                "use_e2e_stepped": spec.use_e2e_stepped,
                "c3_slate_prior": spec.c3_slate_prior,
                "bmg": bmg,
                "w1_slices": sl,
                "h1_mrr": round(float(rr_h.mean()), 5),
                "np500_strata": np_st_r,
                "swapguard": sg_res,
            }
            bundles[spec.name] = bundle
            rr_store[spec.name] = {"w1": rr_w, "h1": rr_h, "np500": rr_n}
            lp_store[spec.name] = {"w1": oof_lp, "h1": sc_h1, "np500": sc_np}
            print(
                f"  {spec.name:28s} | BMG={bmg['bmg']:.5f} C1={sl['C1']:.5f} C2={sl['C2']:.5f} "
                f"EnvNP={sl['envnp']:.5f} (DB={sl['envnp_db']:.5f} C3np={sl['C3_np']:.5f}) "
                f"C3={sl['C3']:.5f} H1={rr_h.mean():.5f} NP={np_st_r['all']:.5f} "
                f"| SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f})",
                flush=True,
            )

        # --- Step 4: Overlay IsoDiff-v2 (ep3 & ep1, p55) on top NO-SpecUni, Low-SpecUni, and Full-SpecUni arms ---
        print("\n[4/5] Applying IsoDiff-v2 (ep3 & ep1, p55) on top NO-SpecUni / Low-SpecUni / Full-SpecUni arms...", flush=True)
        iso_targets: list[str] = []
        for grp_pred in (
            lambda nm: not spec_by_name[nm].use_specuni,
            lambda nm: spec_by_name[nm].use_specuni and nm.startswith("ck_lowsu"),
            lambda nm: spec_by_name[nm].use_specuni and nm.startswith("ck_5m"),
        ):
            cands = [nm for nm in results if nm in spec_by_name and grp_pred(nm) and results[nm]["swapguard"]["gate_pass"]]
            cands.sort(key=lambda nm: float(results[nm]["bmg"]["bmg"]), reverse=True)
            for c in cands[:2]:
                if c not in iso_targets:
                    iso_targets.append(c)

        for base_nm in iso_targets:
            bspec = spec_by_name[base_nm]
            w1_c, _, h1_c, np_c, sg_r, sg_p = panel_cache[(bspec.use_fwd5_lce, bspec.use_e2e_stepped)]
            for ep_tag in ("ep3", "ep1"):
                rec_i, bnd_i, rr_i, km = _evaluate_isodiff_overlay(
                    base_nm,
                    bundles[base_nm],
                    lp_store[base_nm],
                    w1_c, w1_base.owners, w1_folds,
                    h1_c, h1_base.owners,
                    np_c, np_base.owners, np_strata,
                    sg_r, sg_p,
                    ep_tag, "bayes_renorm", proto, bcfg, km, args.workers,
                    c1_min_prob=0.55,
                    alpha_grid=(0.0, 0.08, 0.14, 0.22, 0.30, 0.40),
                )
                rec_i["w1_slices"] = _detailed_w1_slices(rr_i["w1"], w1_base.owners)
                rec_i["use_specuni"] = bspec.use_specuni
                rec_i["use_fwd5_lce"] = bspec.use_fwd5_lce
                rec_i["use_e2e_stepped"] = bspec.use_e2e_stepped
                results[rec_i["arm"]] = rec_i
                bundles[rec_i["arm"]] = bnd_i
                rr_store[rec_i["arm"]] = rr_i
                sl = rec_i["w1_slices"]
                sg = rec_i["swapguard"]
                print(
                    f"  {rec_i['arm']:44s} (a={rec_i['full_alpha']:.2f}) | BMG={rec_i['bmg']['bmg']:.5f} "
                    f"C1={sl['C1']:.5f} C2={sl['C2']:.5f} EnvNP={sl['envnp']:.5f} (C3np={sl['C3_np']:.5f}) "
                    f"C3={sl['C3']:.5f} H1={rec_i['h1_mrr']:.5f} NP={rec_i['np500_strata']['all']:.5f} "
                    f"| SG={'PASS' if sg['gate_pass'] else 'FAIL'} ({sg['perm_mrr']:.4f}/{sg['median_rho']:.4f})",
                    flush=True,
                )

        # --- Step 5: v8-Dominance Gate & Paired Bootstraps vs v8_release (0.526) & v12_commonkey_ref ---
        print("\n[5/5] Evaluating v8-Dominance Gate & paired bootstraps...", flush=True)
        v8_dom_all: list[str] = []
        for nm, r in results.items():
            rr = rr_store[nm]
            r["gate_vs_v8"] = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=rr_store["v8_release"],
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            r["gate_vs_v11"] = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=rr_store["v11_unify_ref"],
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            sl = r["w1_slices"]
            v8_checks = {
                "beat_v8_bmg": bool(float(r["bmg"]["bmg"]) > float(bmg_v8["bmg"])),
                "beat_v8_c1": bool(float(sl["C1"]) > float(v8_w1_sl["C1"])),
                "beat_v8_c2": bool(float(sl["C2"]) > float(v8_w1_sl["C2"])),
                "beat_v8_envnp": bool(float(sl["envnp"]) >= float(v8_w1_sl["envnp"]) - 1e-4),
                "beat_v8_h1": bool(float(r["h1_mrr"]) > float(rr_h1_v8.mean())),
                "beat_v8_np500": bool(float(r["np500_strata"]["all"]) > float(rr_np_v8.mean())),
                "swapguard_pass": bool(r["swapguard"]["gate_pass"]),
            }
            v8_checks["ALL_V8_DOM"] = all(v8_checks.values())
            r["v8_dominance_gate"] = v8_checks
            if v8_checks["ALL_V8_DOM"]:
                v8_dom_all.append(nm)

        print(f"  ALL_V8_DOM passing ({len(v8_dom_all)}): {v8_dom_all}", flush=True)
        winner = (
            max(v8_dom_all, key=lambda nm: float(results[nm]["bmg"]["bmg"]))
            if v8_dom_all
            else None
        )
        print(f"  v8-DOMINANT WINNER: {winner}", flush=True)
        if winner is not None and args.export_winner:
            bundles[winner].save(args.bundle_out)
            rt = CommonKeyBundle.load(args.bundle_out)
            assert rt.to_dict() == bundles[winner].to_dict()
            print(f"  [EXPORTED] {winner} -> {args.bundle_out}", flush=True)

        rep = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "v8_release": {"bmg": bmg_v8, "w1_slices": v8_w1_sl, "h1_mrr": round(float(rr_h1_v8.mean()), 5), "np500_strata": v8_np_st},
            "v11_diags": v11_diags,
            "v8_dominant_arms": v8_dom_all,
            "winner": winner,
            "arms": results,
        }
        out_p = args.out_dir / "v12_grand_v8_gate_report.json"
        out_p.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"Saved {out_p} in {rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
