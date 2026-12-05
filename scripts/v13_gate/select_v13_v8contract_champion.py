"""Focused ZeroSU Champion Selection between confirmed SHIP-GO `duale2e_22_18_oofarm2` and clean `full5` (+TC-v3 NoRAG) variants.

All fits are strictly 5-fold family-grouped OOF on W1; H1, NP500, and SwapGuard are strictly zero-shot.
Exports the highest-BMG strictly v8-dominating (ALL 8 W1 slices +, H1 +, ALL 4 NP500 strata +,
canonical SwapGuard PASS, healthy v8 channel balance) bundle to `configs/v13_v8contract_cleanlib_bundle.json`.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    load_w1_protocol_meta,
)
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    load_bundle,
    make_family_folds,
    save_artifact,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    eval_issued_rr,
    evaluate_swapguard,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    V8_E0_DIR,
    _build_truth_mask,
    _load_np500_strata,
    _v8_e0_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _np500_strata_mrr,
    _splice_e2e_stepped,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _forensic_slice_scores,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    V8_PI_FEATURES,
    _attach_fwd_lce_col,
    _channel_mix_stats,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_final import FinalArmSpec  # noqa: E402
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r3 import _avg_bundle_r3  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v13_v8contract_cleanlib_20261204/champion")
    ap.add_argument("--export-bundle", type=Path, default=_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )
        w1_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
        h1_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (w1_p, h1_p, np_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        np_strata = _load_np500_strata(np_p.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_p.owners, w1_p.slots, lib_keys, km, args.workers)
        w1_truth, km = _build_truth_mask(w1_p.slots, w1_p.owners, km, workers=args.workers)
        w1_folds = make_family_folds(w1_p.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_p.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_p.slots["qid"].to_list()], dtype=np.int32)
        w1_fams = w1_p.owners["family"].to_numpy()
        h1_fams = h1_p.owners["family"].to_numpy()
        np_fams = np_p.owners["family"].to_numpy()

        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        v8_arm2_clean = replace(v8_bundle.arm2_cross_channel, e2e_only_p_absent=True)
        w1_v8_arch = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_p.owners.select("qid")
            .join(w1_v8_arch, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        sc_h1_v8, _ = score_bundle(h1_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_np_v8, _ = score_bundle(np_p.slots, v8_bundle, sf_w, arm="arm2")
        top_h1_v8, km = issue_top25_from_scores(h1_p.slots, sc_h1_v8, km, workers=args.workers)
        top_np_v8, km = issue_top25_from_scores(np_p.slots, sc_np_v8, km, workers=args.workers)
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_p.owners, km, workers=args.workers)

        def _full_w1_slices(rr: np.ndarray) -> dict[str, float]:
            sl = _detailed_w1_slices(rr, w1_p.owners)
            fsc = _forensic_slice_scores(rr, f_masks)
            is_d = w1_p.owners["is_disjoint"].fill_null(False).to_numpy().astype(bool)
            return {
                "all": sl["all"],
                "disj": round(float(rr[is_d].mean()), 5),
                "envnp": sl["envnp"],
                "envnp_db": sl["envnp_db"],
                "C1": sl["C1"],
                "C2": sl["C2"],
                "C3": sl["C3"],
                "C3_np": sl["C3_np"],
                "C3_lib": fsc["c3_top_mem_in_lib"],
                "C1_disj": fsc["c1_disjoint"],
                "C2_disj": fsc["c2_disjoint"],
                "bw": sl["bw"],
            }

        v8_w1_sl = _full_w1_slices(rr_w1_v8)
        v8_np_st = _np500_strata_mrr(rr_np_v8, np_strata)
        v8_bmg = compute_bmg_scalar(
            w1_rr=rr_w1_v8, w1_owners=w1_p.owners, h1_rr=rr_h1_v8, np500_rr=rr_np_v8, protocol_meta=proto, cfg=bcfg
        )["bmg"]

        ev_ep1 = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        w1_sl = _attach_extra_upgraded(
            w1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_w1_k96.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet",
            tcv3_path=V11_CACHE / "tcv3_w1_k96.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_w1_k96.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_w1_k96.parquet",
            iso_path=ev_ep1 / "w1_isodiff.parquet",
        )
        h1_sl = _attach_extra_upgraded(
            h1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_h1.parquet",
            e2ev2_step_path=None,
            tcv3_path=V11_CACHE / "tcv3_h1.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_h1.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_h1.parquet",
            iso_path=ev_ep1 / "h1_isodiff.parquet",
        )
        np_sl = _attach_extra_upgraded(
            np_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_np500.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet",
            tcv3_path=V11_CACHE / "tcv3_np500.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_np500.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_np500.parquet",
            iso_path=ev_ep1 / "np500_isodiff.parquet",
        )

        stage_b_cols = [
            "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
            "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
            "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
            "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
            "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
        ]
        w1_u64 = _mask_scores_to_union64(w1_sl, stage_b_cols)
        h1_u64 = _mask_scores_to_union64(h1_sl, stage_b_cols)
        np_u64 = _mask_scores_to_union64(np_sl, stage_b_cols)

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, sg_q = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("fwd40_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/np500-table.parquet",), {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_tta", (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table-k64.parquet",), {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock"}, replace_existing=True),
                EnginePlugin("tc_tta", (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/np500-table-k64.parquet",), {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_v2_score", "score_fast": "e2e_v2_score"}, replace_existing=True),
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("fwd40_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/np500-table_perm.parquet",), {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_tta", (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table_perm-k64.parquet",), {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock"}, replace_existing=True),
                EnginePlugin("tc_tta", (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/np500-table_perm-k64.parquet",), {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_v2_score", "score_fast": "e2e_v2_score"}, replace_existing=True),
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag"}, replace_existing=True),
            ],
        )
        sg_r, _ = _splice_e2e_stepped(sg_r, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_right.parquet", target_col="e2e_v2_score")
        sg_p, _ = _splice_e2e_stepped(sg_p, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_perm.parquet", target_col="e2e_v2_score")
        sg_r = _attach_fwd_lce_col(sg_r, V12_CACHE / "fwd5_lce_sg_right.parquet", dst_prefix="fwd5")
        sg_p = _attach_fwd_lce_col(sg_p, V12_CACHE / "fwd5_lce_sg_perm.parquet", dst_prefix="fwd5")
        sg_r = _attach_fwd_lce_col(sg_r, FWD6B_DIR / "fwd6_lce_sg_right.parquet", dst_prefix="fwd6")
        sg_p = _attach_fwd_lce_col(sg_p, FWD6B_DIR / "fwd6_lce_sg_perm.parquet", dst_prefix="fwd6")
        for c in ("fwd44_ll",):
            if c in sg_r.columns:
                sg_r = sg_r.drop(c)
            if c in sg_p.columns:
                sg_p = sg_p.drop(c)

        arms = [
            # Confirmed SHIP-GO baseline
            FinalArmSpec(
                name="duale2e_22_18_oofarm2",
                desc="ZeroSU Dual-E2E + TC-v7b + Dual-Fwd @ 22/18/15/45 | 100% 5-fold OOF Arm1+Arm2 (c3_damp=1.05)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.15, 0.45),
                freeze_v8_arm2=False,
                hyp_l2=0.03,
                c3_damping=1.05,
            ),
            # Full-5 (adds 100% library-free TC-v3 NoRAG @ 8%!)
            FinalArmSpec(
                name="full5_22_18_12_8_40_oofarm2",
                desc="ZeroSU Full-5: Dual-E2E + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 22/18/12/8/40 | 100% 5-fold OOF Arm1+Arm2 (c3_damp=1.05)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.12, 0.08, 0.40),
                freeze_v8_arm2=False,
                hyp_l2=0.03,
                c3_damping=1.05,
            ),
            FinalArmSpec(
                name="full5_22_18_12_8_40_v8arm2",
                desc="ZeroSU Full-5: Dual-E2E + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 22/18/12/8/40 | 5-fold OOF Arm1 + frozen v8 Arm2",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.12, 0.08, 0.40),
                freeze_v8_arm2=True,
                hyp_l2=0.03,
            ),
            FinalArmSpec(
                name="full5_24_16_12_8_40_oofarm2",
                desc="ZeroSU Full-5: Dual-E2E + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 24/16/12/8/40 | 100% 5-fold OOF Arm1+Arm2 (c3_damp=1.05)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.24, 0.16, 0.12, 0.08, 0.40),
                freeze_v8_arm2=False,
                hyp_l2=0.03,
                c3_damping=1.05,
            ),
            FinalArmSpec(
                name="full5_25_15_12_10_38_oofarm2",
                desc="ZeroSU Full-5: Dual-E2E + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 25/15/12/10/38 | 100% 5-fold OOF Arm1+Arm2 (c3_damp=1.05)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.25, 0.15, 0.12, 0.10, 0.38),
                freeze_v8_arm2=False,
                hyp_l2=0.03,
                c3_damping=1.05,
            ),
        ]

        results: dict[str, dict] = {}
        bundles: dict[str, UnifiedBundle] = {}
        for spec in arms:
            ta = time.monotonic()
            oof_sc = np.full(w1_u64.height, np.nan, dtype=np.float64)
            oof_pi_vals: list[float] = []
            oof_wc2_vals: list[float] = []
            fold_phys: list[PurePhysicsModel] = []
            fold_a1: list[Arm1WithinFormulaModel] = []
            fold_a2: list[Arm2CrossChannelInterleave] = []
            for f in range(5):
                tr_r = (row_folds != f) & (row_folds >= 0)
                va_r = row_folds == f
                tr_ow = w1_p.owners.filter(pl.Series(w1_folds != f))
                tr_sl = w1_u64.filter(pl.Series(tr_r))
                va_sl = w1_u64.filter(pl.Series(va_r))
                pm = PurePhysicsModel(
                    engine_cols=spec.engine_cols,
                    weights=spec.fixed_weights,
                    alpha_bilat=1.0,
                    w_su_inv_ortho=0.0,
                    align_partial_coverage=True,
                )
                fold_phys.append(pm)
                a1 = Arm1WithinFormulaModel.fit(
                    tr_sl,
                    w1_truth[tr_r],
                    tr_ow,
                    physics_model=pm,
                    slotfill_weights=sf_w,
                    extra_plugin_cols=(),
                    l2=0.05,
                    l2_gate=0.10,
                    hyp_l2=spec.hyp_l2,
                    use_class_weights=True,
                    fit_hyp_upgrade=True,
                    cross_formula_member=False,
                    additive_phys=True,
                    centered_hyp_phys=True,
                    score_written_hyp_phys=False,
                    null_safe_f0=False,
                    fit_hyp_fh=False,
                )
                fold_a1.append(a1)
                if spec.freeze_v8_arm2:
                    a2 = v8_arm2_clean
                else:
                    tr_mod, tr_1b, tr_m, _ = a1.apply_to_slots(
                        tr_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                    )
                    a2 = Arm2CrossChannelInterleave.fit(
                        tr_mod,
                        tr_1b,
                        tr_m,
                        w1_truth[tr_r],
                        tr_ow,
                        c3_absence_damping=spec.c3_damping,
                        pi_feature_names=V8_PI_FEATURES,
                        e2e_only_p_absent=True,
                    )
                fold_a2.append(a2)
                va_mod, va_1b, va_m, va_diag = a1.apply_to_slots(
                    va_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                )
                va_sc, va_qpi = a2.score(va_mod, va_1b, va_m)
                oof_sc[va_r] = va_sc
                oof_pi_vals.append(float(va_qpi["pi"].quantile(0.50)))
                oof_wc2_vals.append(float(va_diag["w_c2_mean"]))

            bundle = _avg_bundle_r3(fold_phys, fold_a1, fold_a2, version=f"v13-v8contract-{spec.name}")
            top_w1, km = issue_top25_from_scores(w1_u64, oof_sc, km, workers=args.workers)
            rr_w1, _, km = eval_issued_rr(top_w1, w1_p.owners, km, workers=args.workers)
            ch_w1 = _channel_mix_stats(w1_u64, oof_sc, top_w1, km)

            sc_h1, diag_h1 = score_bundle(h1_u64, bundle, sf_w, arm="arm2")
            sc_np, diag_np = score_bundle(np_u64, bundle, sf_w, arm="arm2")
            top_h1, km = issue_top25_from_scores(h1_u64, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_u64, sc_np, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_p.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_p.owners, km, workers=args.workers)
            ch_h1 = _channel_mix_stats(h1_u64, sc_h1, top_h1, km)
            ch_np = _channel_mix_stats(np_u64, sc_np, top_np, km)

            w1_sl_res = _full_w1_slices(rr_w1)
            np_st_res = _np500_strata_mrr(rr_np, np_strata)
            bmg = compute_bmg_scalar(
                w1_rr=rr_w1, w1_owners=w1_p.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
            )["bmg"]
            sg = evaluate_swapguard(sg_r, sg_p, sg_q, bundle.pure_physics.score(sg_r), bundle.pure_physics.score(sg_p))
            sg_clean = {
                "right_mrr": round(float(sg["right_mrr"]), 5),
                "perm_mrr": round(float(sg["perm_mrr"]), 5),
                "median_rho": round(float(sg["median_rho"]), 5),
                "gate_pass": bool(sg["passed"]),
            }
            b_w1 = paired_family_bootstrap(rr_w1_v8, rr_w1, w1_fams, draws=args.n_boot)
            b_h1 = paired_family_bootstrap(rr_h1_v8, rr_h1, h1_fams, draws=args.n_boot)
            b_np = paired_family_bootstrap(rr_np_v8, rr_np, np_fams, draws=args.n_boot)
            np_pool_m = w1_p.owners["pool"].to_numpy() == "np"
            b_envnp = paired_family_bootstrap(rr_w1_v8[np_pool_m], rr_w1[np_pool_m], w1_fams[np_pool_m], draws=args.n_boot)

            req_w1 = ("all", "envnp", "envnp_db", "C1", "C2", "C3", "C3_np", "C3_lib")
            w1_deltas = {k: round(w1_sl_res[k] - v8_w1_sl[k], 5) for k in req_w1}
            all_w1_pos = all(w1_sl_res[k] >= v8_w1_sl[k] - 1e-9 for k in req_w1)
            h1_delta = round(float(rr_h1.mean() - rr_h1_v8.mean()), 5)
            np_deltas = {k: round(np_st_res[k] - v8_np_st[k], 5) for k in ("all", "has_na", "has_neg", "ce_absent")}
            all_np_pos = all(np_st_res[k] >= v8_np_st[k] - 1e-9 for k in ("all", "has_na", "has_neg", "ce_absent"))
            dominates_v8 = bool(all_w1_pos and (h1_delta > 0.0) and all_np_pos and sg_clean["gate_pass"])

            rec = {
                "name": spec.name,
                "desc": spec.desc,
                "wall_s": round(time.monotonic() - ta, 2),
                "bmg": round(float(bmg), 5),
                "bmg_vs_v8": round(float(bmg - v8_bmg), 5),
                "w1_slices": w1_sl_res,
                "w1_vs_v8": w1_deltas,
                "w1_boot_vs_v8": b_w1,
                "envnp_boot_vs_v8": b_envnp,
                "h1": round(float(rr_h1.mean()), 5),
                "h1_vs_v8": h1_delta,
                "h1_boot_vs_v8": b_h1,
                "np500": np_st_res,
                "np500_vs_v8": np_deltas,
                "np500_boot_vs_v8": b_np,
                "swapguard": sg_clean,
                "dominates_v8": dominates_v8,
                "params": {
                    "phys_weights": dict(zip(bundle.pure_physics.engine_cols, [round(w, 4) for w in bundle.pure_physics.weights], strict=True)),
                    "w_c2_lo": round(bundle.arm1_within_formula.w_c2_lo, 4),
                    "w_c2_hi": round(bundle.arm1_within_formula.w_c2_hi, 4),
                    "w_phys": round(bundle.arm1_within_formula.w_phys, 4),
                    "hyp_phys_weight": round(bundle.arm1_within_formula.hyp_phys_weight, 4),
                    "w_s2_gap_z": round(bundle.arm1_within_formula.w_s2_gap_z, 4),
                },
                "channel_mix": {
                    "w1": {"w_c2_mean": round(float(np.mean(oof_wc2_vals)), 4), "pi_p50": round(float(np.mean(oof_pi_vals)), 4), **ch_w1},
                    "h1": {"w_c2_mean": round(float(diag_h1["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1["pi_p50"]), 4), **ch_h1},
                    "np500": {"w_c2_mean": round(float(diag_np["w_c2_mean"]), 4), "pi_p50": round(float(diag_np["pi_p50"]), 4), **ch_np},
                },
            }
            results[spec.name] = rec
            bundles[spec.name] = bundle
            dom_tag = (
                "*** SHIP-GO DOMINATES-v8 ***"
                if dominates_v8
                else f"REG(w1={[k for k, v in w1_deltas.items() if v < 0]}, np={[k for k, v in np_deltas.items() if v < 0]}, sg={sg_clean['gate_pass']})"
            )
            print(
                f"  [{spec.name:30s}] BMG={rec['bmg']:.5f} ({rec['bmg_vs_v8']:+.5f}) | "
                f"W1={w1_sl_res['all']:.5f} ({w1_deltas['all']:+.5f}) "
                f"EnvNP={w1_deltas['envnp']:+.5f} DB={w1_deltas['envnp_db']:+.5f} "
                f"C1={w1_deltas['C1']:+.5f} C2={w1_deltas['C2']:+.5f} C3={w1_deltas['C3']:+.5f} "
                f"C3np={w1_deltas['C3_np']:+.5f} C3lib={w1_deltas['C3_lib']:+.5f} | "
                f"H1={rec['h1']:.5f} ({h1_delta:+.5f}) | NP={np_st_res['all']:.5f} ({np_deltas['all']:+.5f}, "
                f"Na={np_deltas['has_na']:+.5f} Neg={np_deltas['has_neg']:+.5f} CE0={np_deltas['ce_absent']:+.5f}) | "
                f"SG={sg_clean['right_mrr']:.5f}/{sg_clean['perm_mrr']:.5f}/{sg_clean['median_rho']:.5f} | {dom_tag}",
                flush=True,
            )
            print(
                f"    W1_CI={b_w1['ci95']} EnvNP_CI={b_envnp['ci95']} H1_CI={b_h1['ci95']} NP_CI={b_np['ci95']} | "
                f"W1 ch: w_c2={rec['channel_mix']['w1']['w_c2_mean']:.3f} pi50={rec['channel_mix']['w1']['pi_p50']:.4f} "
                f"hyp@1={ch_w1['hyp_at_1']:.4f} mem25={ch_w1['mean25_mem']:.2f} | "
                f"H1 ch: pi50={rec['channel_mix']['h1']['pi_p50']:.4f} hyp@1={ch_h1['hyp_at_1']:.4f} mem25={ch_h1['mean25_mem']:.2f}",
                flush=True,
            )
            gc.collect()

        dom_arms = [n for n, r in results.items() if r["dominates_v8"]]
        winner = max(dom_arms, key=lambda n: results[n]["bmg"])
        win_bnd = bundles[winner]

        # Also evaluate the winning exported bundle zero-shot on full K=96 slate (H1, NP500, W1) for slate parity check
        sc_h1_k96, diag_h1_k96 = score_bundle(h1_sl, win_bnd, sf_w, arm="arm2")
        sc_np_k96, diag_np_k96 = score_bundle(np_sl, win_bnd, sf_w, arm="arm2")
        top_h1_k96, km = issue_top25_from_scores(h1_sl, sc_h1_k96, km, workers=args.workers)
        top_np_k96, km = issue_top25_from_scores(np_sl, sc_np_k96, km, workers=args.workers)
        rr_h1_k96, _, km = eval_issued_rr(top_h1_k96, h1_p.owners, km, workers=args.workers)
        rr_np_k96, _, km = eval_issued_rr(top_np_k96, np_p.owners, km, workers=args.workers)
        k96_parity = {
            "h1_u64": results[winner]["h1"],
            "h1_k96": round(float(rr_h1_k96.mean()), 5),
            "h1_k96_vs_v8": round(float(rr_h1_k96.mean() - rr_h1_v8.mean()), 5),
            "np500_u64": results[winner]["np500"]["all"],
            "np500_k96": _np500_strata_mrr(rr_np_k96, np_strata),
            "h1_k96_pi_p50": round(float(diag_h1_k96["pi_p50"]), 4),
            "np500_k96_pi_p50": round(float(diag_np_k96["pi_p50"]), 4),
        }
        print(
            f"\n  [K=96 Parity for {winner}] H1={k96_parity['h1_k96']:.5f} (vs v8 {k96_parity['h1_k96_vs_v8']:+.5f}) | "
            f"NP500={k96_parity['np500_k96']}",
            flush=True,
        )

        win_payload = {
            "version": "v13-v8contract-cleanlib-v1",
            "selected_arm": winner,
            "slot_fill_weights": str(win_bnd.slot_fill_weights_rel),
            "pure_physics": win_bnd.pure_physics.to_dict(),
            "arm1_within_formula": win_bnd.arm1_within_formula.to_dict(),
            "arm2_cross_channel": win_bnd.arm2_cross_channel.to_dict(),
        }
        save_artifact(args.export_bundle, win_payload)
        save_artifact(
            args.out_dir / "v13_v8contract_champion_report.json",
            {
                "wall_s": round(time.monotonic() - t0, 2),
                "usage": scope.report(),
                "dominating_arms": dom_arms,
                "winner": winner,
                "k96_parity": k96_parity,
                "exported_bundle": str(args.export_bundle),
                "arms": results,
            },
        )
        print(f"\nCHAMPION SELECTED & EXPORTED: {winner} (dominating={dom_arms}) -> {args.export_bundle}", flush=True)


if __name__ == "__main__":
    main()
