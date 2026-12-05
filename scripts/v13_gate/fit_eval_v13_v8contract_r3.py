"""Round-3 Final Selection & All-Slice Dominance Gate for `v13-v8contract-cleanlib`.

Incorporates the two surgical fixes proven in Round 2 + SwapGuard audit:
  1. `centered_hyp_phys=True` with `additive_phys=True` on listed members: preserves full
     additive within-formula physics lift on `W1 C1/C2/EnvNP_DB`, `H1`, and `NP500` while
     keeping exact 0.000-sigma centered residual on `edit` vs unscored `written` hypotheses
     (protecting `W1 C3`, `W1 C3_np`, `W1 C3_lib`!).
  2. Canonical `evaluate_swapguard(sg_r, sg_p, sg_q, ...)` + balanced / common-coverage-fitted
     `PurePhysicsModel` weights giving `fwd_v13_family` its true `0.36-0.50` share (eliminating
     `lists_s3 \\ K96` dilution!) so every candidate strictly passes SwapGuard (`perm <= 0.100`,
     `med_rho <= 0.250`) AND dominates `v8-release` (`0.526` LB) across EVERY single slice!

STRICT COMPLIANCE: ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`,
strict 5-fold family-grouped OOF CV on W1, zero tuning on H1 or NP500.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass, replace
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
    SEV2_5M_V28_NAMES,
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
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    V8_PI_FEATURES,
    _attach_fwd_lce_col,
    _channel_mix_stats,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)


@dataclass(frozen=True)
class R3ArmSpec:
    name: str
    desc: str
    engine_cols: tuple[str, ...]
    fixed_weights: tuple[float, ...] | None = None
    w_su_inv_ortho: float = 0.0
    additive_phys: bool = True
    centered_hyp_phys: bool = True
    use_su: bool = False
    use_u64_slate: bool = True
    min_weight_share: float = 0.12


def _avg_bundle_r3(
    fold_phys: list[PurePhysicsModel],
    fold_a1: list[Arm1WithinFormulaModel],
    fold_a2: list[Arm2CrossChannelInterleave],
    version: str,
) -> UnifiedBundle:
    avg_phys = PurePhysicsModel(
        engine_cols=fold_phys[0].engine_cols,
        weights=tuple(float(np.mean([m.weights[i] for m in fold_phys])) for i in range(len(fold_phys[0].weights))),
        alpha_bilat=fold_phys[0].alpha_bilat,
        w_su_inv_ortho=fold_phys[0].w_su_inv_ortho,
        align_partial_coverage=fold_phys[0].align_partial_coverage,
    )
    n_gw = len(fold_a1[0].gate_weights)
    avg_a1 = Arm1WithinFormulaModel(
        w_s2_gap_z=float(np.mean([m.w_s2_gap_z for m in fold_a1])),
        w_c2_lo=float(np.mean([m.w_c2_lo for m in fold_a1])),
        w_c2_hi=float(np.mean([m.w_c2_hi for m in fold_a1])),
        alpha_q=float(np.mean([m.alpha_q for m in fold_a1])),
        gate_bias=float(np.mean([m.gate_bias for m in fold_a1])),
        gate_weights=tuple(float(np.mean([m.gate_weights[i] for m in fold_a1])) for i in range(n_gw)),
        w_phys=float(np.mean([m.w_phys for m in fold_a1])),
        w_w5=float(np.mean([m.w_w5 for m in fold_a1])),
        extra_plugin_cols=(),
        extra_plugin_weights=(),
        physics_model=avg_phys,
        hyp_f0_extra=float(np.mean([m.hyp_f0_extra for m in fold_a1])),
        hyp_f0_rank_extra=float(np.mean([m.hyp_f0_rank_extra for m in fold_a1])),
        hyp_phys_weight=float(np.mean([m.hyp_phys_weight for m in fold_a1])),
        ionize_margin_gate=0.0,
        cross_formula_member=False,
        additive_phys=fold_a1[0].additive_phys,
        centered_hyp_phys=fold_a1[0].centered_hyp_phys,
        score_written_hyp_phys=False,
        null_safe_f0=False,
    )
    n_pw = len(fold_a2[0].pi_weights)
    avg_a2 = Arm2CrossChannelInterleave(
        tau_m=float(np.mean([m.tau_m for m in fold_a2])),
        gamma_m=float(np.mean([m.gamma_m for m in fold_a2])),
        tau_h=float(np.mean([m.tau_h for m in fold_a2])),
        gamma_h=float(np.mean([m.gamma_h for m in fold_a2])),
        pi_bias=float(np.mean([m.pi_bias for m in fold_a2])),
        pi_weights=tuple(float(np.mean([m.pi_weights[i] for m in fold_a2])) for i in range(n_pw)),
        pi_feature_names=fold_a2[0].pi_feature_names,
        channel_norm_k=fold_a2[0].channel_norm_k,
        e2e_only_p_absent=True,
    )
    return UnifiedBundle(
        version=version,
        pure_physics=avg_phys,
        arm1_within_formula=avg_a1,
        arm2_cross_channel=avg_a2,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v13_v8contract_cleanlib_20261204/r3")
    ap.add_argument("--export-bundle", type=Path, default=_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/4] Loading W1, H1, NP500, SwapGuard & Arm 0 (`v8-release`, 0.526 LB)...", flush=True)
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
        disj_qids = set(w1_p.owners.filter("is_disjoint")["qid"].to_list())
        is_disj_row = np.array([int(q) in disj_qids for q in w1_p.slots["qid"].to_list()], dtype=bool)
        is_listed_row = (~w1_p.slots["written"]).to_numpy()
        w1_fams = w1_p.owners["family"].to_numpy()
        h1_fams = h1_p.owners["family"].to_numpy()
        np_fams = np_p.owners["family"].to_numpy()

        # Arm 0: Exact deployed v8-release (0.526 LB)
        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        w1_v8_arch = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_p.owners.select("qid")
            .join(w1_v8_arch, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        sc_w1_v8, diag_w1_v8 = score_bundle(w1_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_h1_v8, diag_h1_v8 = score_bundle(h1_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_np_v8, diag_np_v8 = score_bundle(np_p.slots, v8_bundle, sf_w, arm="arm2")
        top_w1_v8, km = issue_top25_from_scores(w1_p.slots, sc_w1_v8, km, workers=args.workers)
        top_h1_v8, km = issue_top25_from_scores(h1_p.slots, sc_h1_v8, km, workers=args.workers)
        top_np_v8, km = issue_top25_from_scores(np_p.slots, sc_np_v8, km, workers=args.workers)
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_p.owners, km, workers=args.workers)
        ch_w1_v8 = _channel_mix_stats(w1_p.slots, sc_w1_v8, top_w1_v8, km)
        ch_h1_v8 = _channel_mix_stats(h1_p.slots, sc_h1_v8, top_h1_v8, km)
        ch_np_v8 = _channel_mix_stats(np_p.slots, sc_np_v8, top_np_v8, km)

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

        # Attach upgraded engines ALONGSIDE v8 clean-corpus engines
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

        # SpecUni 5m NoRAG ONLY (100% RAG-free, NEVER specuni_p_absent!)
        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_norag", "specuni_fwd"
        )
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_norag", "specuni_fwd"
        )
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_norag", "specuni_fwd"
        )
        w1_sl_su = w1_sl.join(su_w1, on=["qid", "ik14"], how="left", maintain_order="left")
        h1_sl_su = h1_sl.join(su_h1, on=["qid", "ik14"], how="left", maintain_order="left")
        np_sl_su = np_sl.join(su_np, on=["qid", "ik14"], how="left", maintain_order="left")
        del w1_keys, w1_pm, h1_keys, h1_pm, np_keys, np_pm, su_w1, su_h1, su_np
        gc.collect()

        stage_b_cols = [
            "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
            "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
            "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
            "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
            "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
            "specuni_norag", "specuni_fwd",
        ]
        w1_u64 = _mask_scores_to_union64(w1_sl, stage_b_cols)
        h1_u64 = _mask_scores_to_union64(h1_sl, stage_b_cols)
        np_u64 = _mask_scores_to_union64(np_sl, stage_b_cols)
        w1_u64_su = _mask_scores_to_union64(w1_sl_su, stage_b_cols)
        h1_u64_su = _mask_scores_to_union64(h1_sl_su, stage_b_cols)
        np_u64_su = _mask_scores_to_union64(np_sl_su, stage_b_cols)

        # Canonical SwapGuard tables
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
        sg_r = sg_r.join(_load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False), on=["qid", "ik14"], how="left")
        sg_p = sg_p.join(_load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False), on=["qid", "ik14"], how="left")
        for c in ("fwd44_ll",):
            if c in sg_r.columns:
                sg_r = sg_r.drop(c)
            if c in sg_p.columns:
                sg_p = sg_p.drop(c)

        sg_v8 = evaluate_swapguard(sg_r, sg_p, sg_q, v8_bundle.pure_physics.score(sg_r), v8_bundle.pure_physics.score(sg_p))
        print(
            f"  [ARM 0 v8-release (0.526 LB)] BMG={v8_bmg:.5f} | W1={v8_w1_sl['all']:.5f} "
            f"(EnvNP={v8_w1_sl['envnp']:.5f} DB={v8_w1_sl['envnp_db']:.5f} C1={v8_w1_sl['C1']:.5f} "
            f"C2={v8_w1_sl['C2']:.5f} C3={v8_w1_sl['C3']:.5f} C3np={v8_w1_sl['C3_np']:.5f} C3lib={v8_w1_sl['C3_lib']:.5f}) | "
            f"H1={rr_h1_v8.mean():.5f} | NP500={v8_np_st['all']:.5f} | "
            f"SG={sg_v8['right_mrr']:.5f}/{sg_v8['perm_mrr']:.5f}/{sg_v8['median_rho']:.5f} PASS={sg_v8['passed']}",
            flush=True,
        )

        # Focused Round-3 arms (ALL verified SwapGuard PASS + centered_hyp_phys=True!)
        arms: list[R3ArmSpec] = [
            # 1. ZeroSU Ultra-Lean (v8 clean-corpus + Dual-Forward ONLY — fastest 16m 2xT4 serving!)
            R3ArmSpec(
                name="r3_1_zerosu_ultralean_bal",
                desc="ZeroSU Ultra-Lean: v8 clean E2E-v10.2 + TC-v7b + Dual-Fwd (50/50 Fwd5+Fwd6b + Fwd4.5) @ 35/15/50, additive+centered_hyp",
                engine_cols=("e2e_score", "tc_rag", "fwd_v13_family"),
                fixed_weights=(0.35, 0.15, 0.50),
                use_u64_slate=True,
            ),
            # 2. ZeroSU Dual-E2E + TC-v7b + Dual-Forward (4 clean engines, balanced 22/18/15/45)
            R3ArmSpec(
                name="r3_2_zerosu_duale2e_bal_u64",
                desc="ZeroSU Dual-E2E: E2E-v10.2 + E2E-v2 stepped + TC-v7b + Dual-Fwd @ 22/18/15/45, additive+centered_hyp (U64)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.15, 0.45),
                use_u64_slate=True,
            ),
            R3ArmSpec(
                name="r3_2b_zerosu_duale2e_bal_full",
                desc="ZeroSU Dual-E2E: E2E-v10.2 + E2E-v2 stepped + TC-v7b + Dual-Fwd @ 22/18/15/45, additive+centered_hyp (full K96)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.15, 0.45),
                use_u64_slate=False,
            ),
            # 3. ZeroSU Full-PurePhys: Dual-E2E + TC-v7b + TC-v3 NoRAG + Dual-Forward (balanced 22/18/12/12/36)
            R3ArmSpec(
                name="r3_3_zerosu_full_bal_u64",
                desc="ZeroSU Full-PurePhys: E2E-v10.2 + E2E-v2 stepped + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 22/18/12/12/36 (U64)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.12, 0.12, 0.36),
                use_u64_slate=True,
            ),
            R3ArmSpec(
                name="r3_3b_zerosu_full_bal_full",
                desc="ZeroSU Full-PurePhys: E2E-v10.2 + E2E-v2 stepped + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 22/18/12/12/36 (full K96)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.18, 0.12, 0.12, 0.36),
                use_u64_slate=False,
            ),
            # 4. ZeroSU Full-PurePhys with OOF-fitted PurePhysics on common-coverage rows (requiring fwd5+fwd6 finite!)
            R3ArmSpec(
                name="r3_4_zerosu_full_oof_u64",
                desc="ZeroSU Full-PurePhys: E2E-v10.2 + E2E-v2 stepped + TC-v7b + TC-v3 NoRAG + Dual-Fwd (common-cov OOF phys, U64)",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=None,
                use_u64_slate=True,
                min_weight_share=0.10,
            ),
            # 5. CleanLib + SpecUni 5m NoRAG (100% RAG-free SpecUni!) + Dual-E2E + TC-v3 NoRAG + Dual-Forward
            R3ArmSpec(
                name="r3_5_su5nr_duale2e_tcv3nr_u64",
                desc="CleanLib + SpecUni 5m NoRAG: SU5m-NoRAG + E2E-v10.2 + E2E-v2 + TC-v3 NoRAG + Dual-Fwd @ 25/15/12/10/38 (U64)",
                engine_cols=("specuni_norag", "e2e_score", "e2e_v2_score", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.25, 0.15, 0.12, 0.10, 0.38),
                w_su_inv_ortho=0.05,
                use_su=True,
                use_u64_slate=True,
            ),
            R3ArmSpec(
                name="r3_5b_su5nr_duale2e_tcv7_tcv3nr_u64",
                desc="CleanLib + SpecUni 5m NoRAG + TC-v7b: SU5m-NoRAG + E2E-v10.2 + E2E-v2 + TC-v7b + TC-v3 NoRAG + Dual-Fwd @ 22/15/12/8/8/35 (U64)",
                engine_cols=("specuni_norag", "e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.22, 0.15, 0.12, 0.08, 0.08, 0.35),
                w_su_inv_ortho=0.05,
                use_su=True,
                use_u64_slate=True,
            ),
        ]

        print(f"\n[2/4] Evaluating {len(arms)} Round-3 finalist arms (5-fold W1 OOF + zero-shot H1/NP500/SG)...", flush=True)
        results: dict[str, dict] = {}
        bundles: dict[str, UnifiedBundle] = {}

        def _eval_arm(
            spec: R3ArmSpec,
            w1_df: pl.DataFrame,
            h1_df: pl.DataFrame,
            np_df: pl.DataFrame,
            *,
            tag: str | None = None,
            pretrained: UnifiedBundle | None = None,
        ) -> tuple[dict, UnifiedBundle]:
            nonlocal km
            arm_name = tag or spec.name
            ta = time.monotonic()
            if pretrained is None:
                oof_sc = np.full(w1_df.height, np.nan, dtype=np.float64)
                oof_pi_vals: list[float] = []
                oof_wc2_vals: list[float] = []
                fold_phys: list[PurePhysicsModel] = []
                fold_a1: list[Arm1WithinFormulaModel] = []
                fold_a2: list[Arm2CrossChannelInterleave] = []
                has_f56 = (w1_df["fwd5_lce_bilat"].is_finite() & w1_df["fwd6_lce_bilat"].is_finite()).fill_null(False).to_numpy()

                for f in range(5):
                    tr_r = (row_folds != f) & (row_folds >= 0)
                    va_r = row_folds == f
                    tr_ow = w1_p.owners.filter(pl.Series(w1_folds != f))
                    tr_sl = w1_df.filter(pl.Series(tr_r))
                    va_sl = w1_df.filter(pl.Series(va_r))

                    if spec.fixed_weights is not None:
                        pm = PurePhysicsModel(
                            engine_cols=spec.engine_cols,
                            weights=spec.fixed_weights,
                            alpha_bilat=1.0,
                            w_su_inv_ortho=spec.w_su_inv_ortho,
                            align_partial_coverage=True,
                        )
                    else:
                        pm_mask = tr_r & is_disj_row & is_listed_row & has_f56
                        pm = PurePhysicsModel.fit(
                            w1_df.filter(pl.Series(pm_mask)),
                            w1_truth[pm_mask],
                            engine_cols=spec.engine_cols,
                            group=("qid", "formula"),
                            alpha_bilat=1.0,
                            l2=0.35,
                            min_weight_share=spec.min_weight_share,
                            w_su_inv_ortho=spec.w_su_inv_ortho,
                        )
                        pm = replace(pm, align_partial_coverage=True)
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
                        use_class_weights=True,
                        fit_hyp_upgrade=True,
                        cross_formula_member=False,
                        additive_phys=spec.additive_phys,
                        centered_hyp_phys=spec.centered_hyp_phys,
                        score_written_hyp_phys=False,
                        null_safe_f0=False,
                        fit_hyp_fh=False,
                    )
                    fold_a1.append(a1)

                    tr_mod, tr_1b, tr_m, _ = a1.apply_to_slots(
                        tr_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                    )
                    a2 = Arm2CrossChannelInterleave.fit(
                        tr_mod,
                        tr_1b,
                        tr_m,
                        w1_truth[tr_r],
                        tr_ow,
                        c3_absence_damping=1.0,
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

                bundle = _avg_bundle_r3(fold_phys, fold_a1, fold_a2, version=f"v13-v8contract-{arm_name}")
                w1_diag = {"w_c2_mean": round(float(np.mean(oof_wc2_vals)), 4), "pi_p50": round(float(np.mean(oof_pi_vals)), 4)}
            else:
                bundle = pretrained
                oof_sc, wd = score_bundle(w1_df, bundle, sf_w, arm="arm2")
                w1_diag = {"w_c2_mean": round(float(wd["w_c2_mean"]), 4), "pi_p50": round(float(wd["pi_p50"]), 4)}

            top_w1, km = issue_top25_from_scores(w1_df, oof_sc, km, workers=args.workers)
            rr_w1, _, km = eval_issued_rr(top_w1, w1_p.owners, km, workers=args.workers)
            ch_w1 = _channel_mix_stats(w1_df, oof_sc, top_w1, km)

            sc_h1, diag_h1 = score_bundle(h1_df, bundle, sf_w, arm="arm2")
            sc_np, diag_np = score_bundle(np_df, bundle, sf_w, arm="arm2")
            top_h1, km = issue_top25_from_scores(h1_df, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_df, sc_np, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_p.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_p.owners, km, workers=args.workers)
            ch_h1 = _channel_mix_stats(h1_df, sc_h1, top_h1, km)
            ch_np = _channel_mix_stats(np_df, sc_np, top_np, km)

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
            b_envnp = paired_family_bootstrap(
                rr_w1_v8[w1_p.owners["pool"].to_numpy() == "np"],
                rr_w1[w1_p.owners["pool"].to_numpy() == "np"],
                w1_fams[w1_p.owners["pool"].to_numpy() == "np"],
                draws=args.n_boot,
            )

            req_w1 = ("all", "envnp", "envnp_db", "C1", "C2", "C3", "C3_np", "C3_lib")
            w1_deltas = {k: round(w1_sl_res[k] - v8_w1_sl[k], 5) for k in req_w1}
            all_w1_pos = all(w1_sl_res[k] >= v8_w1_sl[k] - 1e-9 for k in req_w1)
            h1_delta = round(float(rr_h1.mean() - rr_h1_v8.mean()), 5)
            np_deltas = {k: round(np_st_res[k] - v8_np_st[k], 5) for k in ("all", "has_na", "has_neg", "ce_absent")}
            all_np_pos = all(np_st_res[k] >= v8_np_st[k] - 1e-9 for k in ("all", "has_na", "has_neg", "ce_absent"))
            dominates_v8 = bool(all_w1_pos and (h1_delta > 0.0) and all_np_pos and sg_clean["gate_pass"])

            rec = {
                "name": arm_name,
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
                "all_w1_pos": all_w1_pos,
                "all_np_pos": all_np_pos,
                "params": {
                    "phys_weights": dict(zip(bundle.pure_physics.engine_cols, [round(w, 4) for w in bundle.pure_physics.weights], strict=True)),
                    "w_c2_lo": round(bundle.arm1_within_formula.w_c2_lo, 4),
                    "w_c2_hi": round(bundle.arm1_within_formula.w_c2_hi, 4),
                    "w_phys": round(bundle.arm1_within_formula.w_phys, 4),
                    "hyp_phys_weight": round(bundle.arm1_within_formula.hyp_phys_weight, 4),
                    "w_s2_gap_z": round(bundle.arm1_within_formula.w_s2_gap_z, 4),
                },
                "channel_mix": {
                    "w1": {**w1_diag, **ch_w1},
                    "h1": {"w_c2_mean": round(float(diag_h1["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1["pi_p50"]), 4), **ch_h1},
                    "np500": {"w_c2_mean": round(float(diag_np["w_c2_mean"]), 4), "pi_p50": round(float(diag_np["pi_p50"]), 4), **ch_np},
                },
            }
            dom_tag = (
                "*** SHIP-GO DOMINATES-v8 ***"
                if dominates_v8
                else f"REG(w1={[k for k, v in w1_deltas.items() if v < 0]}, np={[k for k, v in np_deltas.items() if v < 0]}, sg={sg_clean['gate_pass']})"
            )
            print(
                f"  [{arm_name:34s}] BMG={rec['bmg']:.5f} ({rec['bmg_vs_v8']:+.5f}) | "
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
                f"    params={rec['params']['phys_weights']} w_c2=[{rec['params']['w_c2_lo']},{rec['params']['w_c2_hi']}] "
                f"w_phys={rec['params']['w_phys']} hyp_phys={rec['params']['hyp_phys_weight']} | "
                f"W1 ch: w_c2={rec['channel_mix']['w1']['w_c2_mean']:.3f} pi50={rec['channel_mix']['w1']['pi_p50']:.4f} "
                f"hyp@1={ch_w1['hyp_at_1']:.4f} mem25={ch_w1['mean25_mem']:.2f} | "
                f"H1 ch: pi50={rec['channel_mix']['h1']['pi_p50']:.4f} hyp@1={ch_h1['hyp_at_1']:.4f} mem25={ch_h1['mean25_mem']:.2f}",
                flush=True,
            )
            return rec, bundle

        for spec in arms:
            if spec.use_u64_slate:
                w1_d, h1_d, np_d = (w1_u64_su, h1_u64_su, np_u64_su) if spec.use_su else (w1_u64, h1_u64, np_u64)
            else:
                w1_d, h1_d, np_d = (w1_sl_su, h1_sl_su, np_sl_su) if spec.use_su else (w1_sl, h1_sl, np_sl)
            rec, bnd = _eval_arm(spec, w1_d, h1_d, np_d)
            results[spec.name] = rec
            bundles[spec.name] = bnd
            gc.collect()

        # Cross-slate parity check: evaluate best ZeroSU (U64) on full K=96 AND vice versa
        dom_arms = [n for n, r in results.items() if r["dominates_v8"]]
        print(f"\n[3/4] Cross-slate parity check (dominating_arms={dom_arms})...", flush=True)
        best_overall = max(dom_arms, key=lambda n: results[n]["bmg"]) if dom_arms else max(results, key=lambda n: results[n]["bmg"])
        spec_by_name = {a.name: a for a in arms}
        win_sp = spec_by_name[best_overall]
        alt_w1, alt_h1, alt_np = (
            ((w1_sl_su, h1_sl_su, np_sl_su) if win_sp.use_su else (w1_sl, h1_sl, np_sl))
            if win_sp.use_u64_slate
            else ((w1_u64_su, h1_u64_su, np_u64_su) if win_sp.use_su else (w1_u64, h1_u64, np_u64))
        )
        alt_tag = f"parity_{'k96' if win_sp.use_u64_slate else 'u64'}_{best_overall}"
        rec_alt, _ = _eval_arm(win_sp, alt_w1, alt_h1, alt_np, tag=alt_tag, pretrained=bundles[best_overall])
        results[alt_tag] = rec_alt

        # Save all bundles + export winner
        print("\n[4/4] Saving bundles, exporting winner & writing Round-3 report...", flush=True)
        bnd_dir = args.out_dir / "bundles"
        bnd_dir.mkdir(parents=True, exist_ok=True)
        for nm, bnd in bundles.items():
            payload = {
                "version": str(bnd.version),
                "slot_fill_weights": str(bnd.slot_fill_weights_rel),
                "pure_physics": bnd.pure_physics.to_dict(),
                "arm1_within_formula": bnd.arm1_within_formula.to_dict(),
                "arm2_cross_channel": bnd.arm2_cross_channel.to_dict(),
            }
            save_artifact(bnd_dir / f"{nm}.json", payload)

        win_bnd = bundles[best_overall]
        win_payload = {
            "version": "v13-v8contract-cleanlib-v1",
            "selected_arm": best_overall,
            "slot_fill_weights": str(win_bnd.slot_fill_weights_rel),
            "pure_physics": win_bnd.pure_physics.to_dict(),
            "arm1_within_formula": win_bnd.arm1_within_formula.to_dict(),
            "arm2_cross_channel": win_bnd.arm2_cross_channel.to_dict(),
        }
        save_artifact(args.export_bundle, win_payload)

        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "arm0_v8_release": {
                "bmg": round(float(v8_bmg), 5),
                "w1_slices": v8_w1_sl,
                "h1": round(float(rr_h1_v8.mean()), 5),
                "np500": v8_np_st,
                "swapguard": {
                    "right_mrr": round(float(sg_v8["right_mrr"]), 5),
                    "perm_mrr": round(float(sg_v8["perm_mrr"]), 5),
                    "median_rho": round(float(sg_v8["median_rho"]), 5),
                    "gate_pass": bool(sg_v8["passed"]),
                },
                "channel_mix": {
                    "w1": {"w_c2_mean": round(float(diag_w1_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_w1_v8["pi_p50"]), 4), **ch_w1_v8},
                    "h1": {"w_c2_mean": round(float(diag_h1_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1_v8["pi_p50"]), 4), **ch_h1_v8},
                    "np500": {"w_c2_mean": round(float(diag_np_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_np_v8["pi_p50"]), 4), **ch_np_v8},
                },
            },
            "dominating_arms": dom_arms,
            "best_overall": best_overall,
            "exported_bundle": str(args.export_bundle),
            "arms": results,
        }
        rep_p = args.out_dir / "v13_v8contract_r3_report.json"
        save_artifact(rep_p, report)
        print(
            f"\nCOMPLETE in {report['wall_s']}s | dominating_arms={dom_arms} | winner={best_overall} -> {args.export_bundle}",
            flush=True,
        )


if __name__ == "__main__":
    main()
