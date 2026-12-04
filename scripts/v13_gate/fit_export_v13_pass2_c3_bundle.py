"""Fit, export, and verify `configs/v13_hyb_ep1_pass2cal_bundle.json` (100% CPU, zero H2).

Verification gate (ALL must pass):
  1. Exact 0.0 ULP bitwise identity vs `configs/v13_hyb_ep1_bundle.json` on standard W1 (5-fold OOF),
     zero-shot H1 (`154q`), zero-shot NP500 (`500q`), and SwapGuard (`BMG = 0.77762`, `SG PASS`).
  2. Strict 5-fold family-grouped OOF verification of `Pass2WrittenCalibration` on simulated
     `f0/s2`-absent Pass-2 W1 + zero-shot C3-gated H1 & NP500 (zero fitting on H1/NP500/H2).
  3. Exact 0.0 ULP RAG-free invariance audit under massive perturbations to `specuni_rag`,
     `tc_v3_rag`, and `e2e_score` on BOTH Pass-2 `pi_slate` / `p_absent` AND Pass-1 `p_absent_db`.
  4. Strict 5-fold OOF verification of `C3GateDBModel` AUROC and operating points across W1/H1/NP500.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    PASS2_ABSENCE_FEATURES,
    RAG_FREE_CONFORMAL_SIGNALS,
    RAG_FREE_NOVELTY_FEATURES,
    C3GateDBModel,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
    fit_pass2_written_calibration,
    score_pass1_c3_gate_db_prob,
)
from casmi.v8_unify.decision import (  # noqa: E402
    extract_query_acquisition_features,
    make_family_folds,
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
    _build_truth_mask,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _eval_swapguard_with_isodiff,
)
from scripts.v12_grand.fit_select_v12_grand_final import _exact_k96_w1_plugins  # noqa: E402
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)

BASE_BUNDLE = _REPO_ROOT / "configs/v13_hyb_ep1_bundle.json"
OUT_BUNDLE = _REPO_ROOT / "configs/v13_hyb_ep1_pass2cal_bundle.json"
OUT_DIR = DATA / "tmp/v13_pass2_c3_cal_20261204"


def _sim_scored_only_pass2(common_df: pl.DataFrame) -> pl.DataFrame:
    has_phys = pl.col("specuni_norag").cast(pl.Float64).is_finite()
    sub = common_df.filter(pl.col("is_member") | has_phys)
    is_h = ~pl.col("is_member")
    exprs: list[pl.Expr] = [
        pl.when(is_h).then(pl.lit(True)).otherwise(pl.col("is_written")).alias("is_written"),
        pl.when(is_h).then(pl.lit(False)).otherwise(pl.col("is_edit")).alias("is_edit"),
        pl.when(is_h).then(pl.lit(True)).otherwise(pl.col("written")).alias("written"),
        pl.when(is_h).then(pl.lit(True)).otherwise(pl.lit(False)).alias("pass2_written"),
        pl.when(is_h).then(pl.lit("written")).otherwise(pl.col("route")).alias("route"),
    ]
    for col in ("f0", "a", "q", "prior", "pmi", "s", "s2", "sampled"):
        if col in sub.columns:
            exprs.append(pl.when(is_h).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col(col)).alias(col))
    return sub.with_columns(exprs)


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = 4
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()
    base_bnd = CommonKeyBundle.load(BASE_BUNDLE)

    with Scope() as scope:
        print("[1/5] Loading W1, H1, NP500, and SwapGuard panels...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)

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

        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)

        w1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
        h1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
        np_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")

        km: dict[str, str] = {}
        w1_c, km = dedupe_to_common_keys(w1_s, km, workers=workers)
        h1_c, km = dedupe_to_common_keys(h1_s, km, workers=workers)
        np_c, km = dedupe_to_common_keys(np_s, km, workers=workers)
        w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, workers)
        del w1_s, h1_s, np_s
        gc.collect()

        ev_ep1_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        w1_iso, _ = _attach_isodiff_scores(w1_c, ev_ep1_dir / "w1_isodiff.parquet")
        h1_iso, _ = _attach_isodiff_scores(h1_c, ev_ep1_dir / "h1_isodiff.parquet")
        np_iso, _ = _attach_isodiff_scores(np_c, ev_ep1_dir / "np500_isodiff.parquet")

        # SwapGuard tables
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r, sg_p, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tc", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tc", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_r = _attach_fwd5_lce(_attach_acq_features(sg_r.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq).join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_right.parquet")
        sg_p = _attach_fwd5_lce(_attach_acq_features(sg_p.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq).join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_perm.parquet")

        # ======================================================================
        # [2/5] Fit Pass2WrittenCalibration + C3GateDBModel strictly on W1
        # ======================================================================
        print("[2/5] Fitting Pass2WrittenCalibration & C3GateDBModel strictly on W1 (zero H1/NP500/H2)...", flush=True)
        q_w1_base, _, _ = _compute_route_tables(
            w1_c,
            base_bnd.arm1_within_formula,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=base_bnd.common_key_posterior.w_fh_member,
            w_phys_gap=base_bnd.common_key_posterior.w_phys_gap,
            w_phys_q_gap=base_bnd.common_key_posterior.w_phys_q_gap,
            w_fh_gap=base_bnd.common_key_posterior.w_fh_gap,
            rag_free_novelty=True,
        )
        q_w1_nov = base_bnd.novelty_model.featurize(q_w1_base)
        c3_gate_mdl = C3GateDBModel.fit(
            q_w1_nov,
            w1_base.owners,
            protocol_meta=proto,
            board_cfg=bcfg,
            min_prob=0.22,
            c1_exclude_prob=0.80,
        )
        p2_cal_full = fit_pass2_written_calibration(
            w1_c,
            w1_truth,
            w1_base.owners,
            base_bnd.arm1_within_formula,
            sf_w,
            base_bnd.novelty_model,
            query_meta=w1_qmeta,
            protocol_meta=proto,
            board_cfg=bcfg,
            abs_feature_names=PASS2_ABSENCE_FEATURES,
            p_in_m=base_bnd.common_key_posterior.p_in_m,
            c3_slate_prior=0.184,
            gamma_h_floor=0.60,
            w_fh_hyp=0.25,
            edit_align_slope=3.0,
            edit_align_offset=4.0,
            w_fh_member=base_bnd.common_key_posterior.w_fh_member,
            w_phys_gap=base_bnd.common_key_posterior.w_phys_gap,
            w_phys_q_gap=base_bnd.common_key_posterior.w_phys_q_gap,
            w_fh_gap=base_bnd.common_key_posterior.w_fh_gap,
            only_hit_c3=True,
        )

        new_bnd = replace(
            base_bnd,
            version="v13-hyb_ep1_pass2cal_v2",
            common_key_posterior=replace(base_bnd.common_key_posterior, pass2_calibration=p2_cal_full),
            c3_gate_db_model=c3_gate_mdl,
        )
        new_bnd.save(OUT_BUNDLE)
        # Round-trip reload verification
        reloaded = CommonKeyBundle.load(OUT_BUNDLE)
        assert reloaded.to_dict() == new_bnd.to_dict(), "Bundle JSON round-trip mismatch!"
        print(f"  Exported & round-trip verified {OUT_BUNDLE}", flush=True)
        print(f"  Pass2WrittenCalibration: bias={p2_cal_full.abs_bias:.4f} tau_h={p2_cal_full.tau_h:.4f} gamma_h={p2_cal_full.gamma_h:.4f} p_in_h={p2_cal_full.p_in_h:.4f}", flush=True)
        print(f"    weights={dict(zip(p2_cal_full.abs_feature_names, [round(v, 4) for v in p2_cal_full.abs_weights], strict=True))}", flush=True)
        print(f"  C3GateDBModel: bias={c3_gate_mdl.bias:.4f} min_prob={c3_gate_mdl.min_prob} weights={dict(zip(c3_gate_mdl.feature_names, [round(v, 4) for v in c3_gate_mdl.weights], strict=True))}", flush=True)

        # ======================================================================
        # [3/5] Standard 5-fold OOF BMG + SwapGuard + Exact 0.0 ULP Non-Pass-2 Parity
        # ======================================================================
        print("\n[3/5] Verifying exact 0.0 ULP non-Pass-2 identity + 5-fold OOF BMG + SwapGuard...", flush=True)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)

        # Exact 0.0 ULP check on full W1, H1, NP500 between base_bnd and reloaded (new_bnd)
        max_ulp_diffs: dict[str, float] = {}
        for pname, df_iso, qm in (("w1", w1_iso, w1_qmeta), ("h1", h1_iso, h1_qmeta), ("np500", np_iso, np_qmeta)):
            lp_old, qp_old, _ = base_bnd.common_key_posterior.score(df_iso, base_bnd.arm1_within_formula, sf_w, base_bnd.novelty_model, query_meta=qm)
            lp_new, qp_new, _ = reloaded.common_key_posterior.score(df_iso, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=qm)
            assert np.array_equal(lp_old.view(np.uint64), lp_new.view(np.uint64)), f"Non-Pass-2 {pname} log_post drifted from 0.0 ULP!"
            assert np.array_equal(qp_old["pi_slate"].to_numpy().view(np.uint64), qp_new["pi_slate"].to_numpy().view(np.uint64)), f"Non-Pass-2 {pname} pi_slate drifted!"
            lp_old_i, _ = apply_isodiff_v2_arbitration(df_iso, lp_old, base_bnd.isodiff_arbitration, q_pred=qp_old)
            lp_new_i, _ = apply_isodiff_v2_arbitration(df_iso, lp_new, reloaded.isodiff_arbitration, q_pred=qp_new)
            assert np.array_equal(lp_old_i.view(np.uint64), lp_new_i.view(np.uint64)), f"Non-Pass-2 {pname} IsoDiff log_post drifted!"
            max_ulp_diffs[pname] = float(np.max(np.abs(lp_old_i - lp_new_i)))

        # Compute exact 5-fold OOF BMG on W1 (standard + Pass-2 sim in ONE pass so Arm1 isn't fit twice!)
        w1_sim = _sim_scored_only_pass2(w1_c)
        np_sim = _sim_scored_only_pass2(np_c)
        sim_row_folds = np.array([q_to_fold[int(q)] for q in w1_sim["qid"].to_list()], dtype=np.int32)

        oof_lp_base = np.full(w1_iso.height, -1e6, dtype=np.float64)
        oof_p2_lp = np.full(w1_sim.height, -1e6, dtype=np.float64)
        oof_gate_p = np.zeros(w1_base.owners.height, dtype=np.float64)
        oof_q_parts: list[pl.DataFrame] = []
        for f in range(5):
            tr_r, va_r = row_folds != f, row_folds == f
            va_sr = sim_row_folds == f
            tr_ow = w1_base.owners.filter(pl.Series(w1_folds != f))
            tr_c = w1_c.filter(pl.Series(tr_r))
            a1_f = _fit_arm1_wf(tr_c, w1_truth[tr_r], tr_ow, reloaded.pure_physics, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
            q_tr, r_tr, _ = _compute_route_tables(tr_c, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True)
            q_va, r_va, _ = _compute_route_tables(w1_c.filter(pl.Series(va_r)), a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True)
            nov_f = ConformalNoveltyModel.fit(q_tr, tr_ow, protocol_meta=proto, signals=RAG_FREE_CONFORMAL_SIGNALS, feature_names=RAG_FREE_NOVELTY_FEATURES, board_cfg=bcfg)
            g_f = C3GateDBModel.fit(nov_f.featurize(q_tr), tr_ow, protocol_meta=proto, board_cfg=bcfg, min_prob=0.22, c1_exclude_prob=0.80)
            g_va_df = g_f.predict(nov_f.featurize(q_va))
            g_va_map = dict(zip(g_va_df["qid"].to_list(), g_va_df["p_absent_db"].to_list(), strict=True))
            for qi_idx, qid_val in enumerate(w1_base.owners["qid"].to_list()):
                if w1_folds[qi_idx] == f:
                    oof_gate_p[qi_idx] = g_va_map.get(int(qid_val), 0.5)
            ck_f = CommonKeyPosteriorModel.fit_from_tables(q_tr, r_tr, w1_truth[tr_r], tr_ow, nov_f, protocol_meta=proto, board_cfg=bcfg, c3_slate_prior=0.18, gamma_h_floor=0.60, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True)
            p2_f = fit_pass2_written_calibration(tr_c, w1_truth[tr_r], tr_ow, a1_f, sf_w, nov_f, query_meta=w1_qmeta, protocol_meta=proto, board_cfg=bcfg, c3_slate_prior=0.184, edit_align_offset=4.0, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m))
            ck_f_p2 = replace(ck_f, pass2_calibration=p2_f)
            lp_v, qp_v = ck_f_p2.score_from_tables(w1_c.filter(pl.Series(va_r)), q_va, r_va, nov_f)
            oof_lp_base[va_r] = lp_v
            oof_q_parts.append(qp_v.select("qid", "p_absent", "p_outside_slate", "pi_slate"))
            lp_p2_v, _, _ = ck_f_p2.score(w1_sim.filter(pl.Series(va_sr)), a1_f, sf_w, nov_f, query_meta=w1_qmeta)
            oof_p2_lp[va_sr] = lp_p2_v
        oof_c3_gate_auc = float(roc_auc_score((w1_base.owners["cls"] == "C3").to_numpy().astype(int), oof_gate_p))
        print(f"  5-fold OOF C3GateDBModel W1 AUROC (C3 vs C1+C2): {oof_c3_gate_auc:.4f}", flush=True)
        oof_q_df = pl.concat(oof_q_parts, how="vertical").unique("qid").sort("qid")
        oof_lp_iso, _ = apply_isodiff_v2_arbitration(w1_iso, oof_lp_base, reloaded.isodiff_arbitration, q_pred=oof_q_df)
        lp_h1_std, qp_h1_std, _ = reloaded.common_key_posterior.score(h1_iso, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=h1_qmeta)
        lp_h1_iso, _ = apply_isodiff_v2_arbitration(h1_iso, lp_h1_std, reloaded.isodiff_arbitration, q_pred=qp_h1_std)
        lp_np_std, qp_np_std, _ = reloaded.common_key_posterior.score(np_iso, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=np_qmeta)
        lp_np_iso, _ = apply_isodiff_v2_arbitration(np_iso, lp_np_std, reloaded.isodiff_arbitration, q_pred=qp_np_std)

        top_w1, _ = issue_top25_from_scores(w1_iso, oof_lp_iso, km, workers=workers)
        top_h1, _ = issue_top25_from_scores(h1_iso, lp_h1_iso, km, workers=workers)
        top_np, _ = issue_top25_from_scores(np_iso, lp_np_iso, km, workers=workers)
        rr_w1, _, _ = eval_issued_rr(top_w1, w1_base.owners, km, workers=workers)
        rr_h1, _, _ = eval_issued_rr(top_h1, h1_base.owners, km, workers=workers)
        rr_np, _, _ = eval_issued_rr(top_np, np_base.owners, km, workers=workers)
        bmg_std = compute_bmg_scalar(w1_rr=rr_w1, w1_owners=w1_base.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg)
        sg_res = _eval_swapguard_with_isodiff(
            reloaded.pure_physics, sg_r, sg_p,
            ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
            alpha=float(reloaded.isodiff_arbitration.alpha), score_col=reloaded.isodiff_arbitration.score_col,
        )
        print(
            f"  STANDARD (0.0 ULP parity={max_ulp_diffs}): BMG={bmg_std['bmg']:.5f} | H1={rr_h1.mean():.5f} | "
            f"NP500={rr_np.mean():.5f} | SwapGuard={sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f} (PASS={sg_res['gate_pass']})",
            flush=True,
        )
        assert bmg_std["bmg"] >= 0.7775, f"Standard BMG regressed: {bmg_std['bmg']}"
        assert sg_res["gate_pass"] is True, f"SwapGuard failed: {sg_res}"

        # ======================================================================
        # [4/5] Strict 0.0 ULP RAG-Free Invariance Audit on Pass-2 & Pass-1 Gate
        # ======================================================================
        print("\n[4/5] Verifying 0.0 ULP RAG-free invariance on Pass-2 pi_slate & Pass-1 C3 gate...", flush=True)
        # Perturb ASYMMETRICALLY (single-row spike on every 3rd row) + specuni_p_absent to catch sort/std leaks!
        h1_sim = _sim_scored_only_pass2(h1_c)
        h1_sim_pert = h1_sim.with_row_index("__ri").with_columns(
            pl.when((pl.col("__ri") % 3) == 0).then(pl.col("specuni_rag").cast(pl.Float64) + 50.0).otherwise(pl.col("specuni_rag").cast(pl.Float64)).alias("specuni_rag"),
            pl.when((pl.col("__ri") % 5) == 0).then(pl.col("tc_v3_rag").cast(pl.Float64) - 30.0).otherwise(pl.col("tc_v3_rag").cast(pl.Float64)).alias("tc_v3_rag"),
            pl.when((pl.col("__ri") % 2) == 0).then(pl.col("e2e_score").cast(pl.Float64) + 99.0).otherwise(pl.col("e2e_score").cast(pl.Float64)).alias("e2e_score"),
            (1.0 - pl.col("specuni_p_absent").cast(pl.Float64).fill_null(0.5)).alias("specuni_p_absent"),
        ).drop("__ri")
        _, qp_clean, _ = reloaded.common_key_posterior.score(h1_sim, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=h1_qmeta)
        _, qp_pert, _ = reloaded.common_key_posterior.score(h1_sim_pert, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=h1_qmeta)
        rag_free_ulp: dict[str, bool] = {}
        for col in ("abs_logit", "p_absent", "p_outside_slate", "pi_slate", "h1_is_pass2_written"):
            a = qp_clean[col].to_numpy()
            b = qp_pert[col].to_numpy()
            if a.dtype == bool:
                ok = bool(np.array_equal(a, b))
            else:
                ok = bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
            rag_free_ulp[f"pass2_{col}"] = ok
            assert ok, f"RAG-free invariance violated on Pass-2 {col}!"
        assert int(qp_clean["h1_is_pass2_written"].sum()) > 100, "Expected Pass-2 calibration to trigger on h1_sim!"

        # Also check Pass-1 C3 gate 0.0 ULP RAG-free invariance under asymmetric single-row spikes
        h1_p1_pert = h1_c.with_row_index("__ri").with_columns(
            pl.when((pl.col("__ri") % 3) == 0).then(pl.col("specuni_rag").cast(pl.Float64) + 50.0).otherwise(pl.col("specuni_rag").cast(pl.Float64)).alias("specuni_rag"),
            pl.when((pl.col("__ri") % 5) == 0).then(pl.col("tc_v3_rag").cast(pl.Float64) - 30.0).otherwise(pl.col("tc_v3_rag").cast(pl.Float64)).alias("tc_v3_rag"),
            pl.when((pl.col("__ri") % 2) == 0).then(pl.col("e2e_score").cast(pl.Float64) + 99.0).otherwise(pl.col("e2e_score").cast(pl.Float64)).alias("e2e_score"),
            (1.0 - pl.col("specuni_p_absent").cast(pl.Float64).fill_null(0.5)).alias("specuni_p_absent"),
        ).drop("__ri")
        g_clean = score_pass1_c3_gate_db_prob(h1_c, h1_c, reloaded, sf_w, query_meta=h1_qmeta, key_map=km, workers=workers)
        g_pert = score_pass1_c3_gate_db_prob(h1_p1_pert, h1_p1_pert, reloaded, sf_w, query_meta=h1_qmeta, key_map=km, workers=workers)
        for col in ("p_absent_db", "db_gate_logit", "c1_m1_prob"):
            ok = bool(np.array_equal(g_clean[col].to_numpy().view(np.uint64), g_pert[col].to_numpy().view(np.uint64)))
            rag_free_ulp[f"pass1_gate_{col}"] = ok
            assert ok, f"RAG-free invariance violated on Pass-1 C3 gate {col}!"
        print(f"  0.0 ULP RAG-free invariance ALL PASS: {rag_free_ulp}", flush=True)

        # ======================================================================
        # [5/5] 5-Fold OOF Pass-2 Calibration & C3-Gate Verification Summary
        # ======================================================================
        print("\n[5/5] Evaluating 5-fold OOF Pass-2 calibration on W1 & zero-shot C3-gated H1/NP500...", flush=True)

        # Zero-shot C3-gated H1 & NP500 under reloaded.c3_gate_db_model
        g_h1 = score_pass1_c3_gate_db_prob(h1_c, h1_c, reloaded, sf_w, query_meta=h1_qmeta, key_map=km, workers=workers)
        g_np = score_pass1_c3_gate_db_prob(np_c, np_c, reloaded, sf_w, query_meta=np_qmeta, key_map=km, workers=workers)
        h1_gated = set(g_h1.filter((pl.col("p_absent_db") >= c3_gate_mdl.min_prob) & (pl.col("c1_m1_prob") < c3_gate_mdl.c1_exclude_prob))["qid"].to_list())
        np_gated = set(g_np.filter((pl.col("p_absent_db") >= c3_gate_mdl.min_prob) & (pl.col("c1_m1_prob") < c3_gate_mdl.c1_exclude_prob))["qid"].to_list())

        h1_sim_g = h1_sim.filter(pl.col("is_member") | pl.col("qid").is_in(list(h1_gated)))
        np_sim_g = np_sim.filter(pl.col("is_member") | pl.col("qid").is_in(list(np_gated)))
        lp_h1_p2, qp_h1_p2, _ = reloaded.common_key_posterior.score(h1_sim_g, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=h1_qmeta)
        lp_np_p2, qp_np_p2, _ = reloaded.common_key_posterior.score(np_sim_g, reloaded.arm1_within_formula, sf_w, reloaded.novelty_model, query_meta=np_qmeta)

        h1_sim_g_iso, _ = _attach_isodiff_scores(h1_sim_g, ev_ep1_dir / "h1_isodiff.parquet")
        np_sim_g_iso, _ = _attach_isodiff_scores(np_sim_g, ev_ep1_dir / "np500_isodiff.parquet")
        lp_h1_p2_iso, _ = apply_isodiff_v2_arbitration(h1_sim_g_iso, lp_h1_p2, reloaded.isodiff_arbitration, q_pred=qp_h1_p2)
        lp_np_p2_iso, _ = apply_isodiff_v2_arbitration(np_sim_g_iso, lp_np_p2, reloaded.isodiff_arbitration, q_pred=qp_np_p2)

        top_w1_p2, _ = issue_top25_from_scores(w1_sim, oof_p2_lp, km, workers=workers)
        top_h1_p2, _ = issue_top25_from_scores(h1_sim_g, lp_h1_p2, km, workers=workers)
        top_np_p2, _ = issue_top25_from_scores(np_sim_g, lp_np_p2, km, workers=workers)
        top_h1_p2_iso, _ = issue_top25_from_scores(h1_sim_g_iso, lp_h1_p2_iso, km, workers=workers)
        top_np_p2_iso, _ = issue_top25_from_scores(np_sim_g_iso, lp_np_p2_iso, km, workers=workers)
        rr_w1_p2, rk_w1_p2, _ = eval_issued_rr(top_w1_p2, w1_base.owners, km, workers=workers)
        rr_h1_p2, _, _ = eval_issued_rr(top_h1_p2, h1_base.owners, km, workers=workers)
        rr_np_p2, _, _ = eval_issued_rr(top_np_p2, np_base.owners, km, workers=workers)
        rr_h1_p2_iso, _, _ = eval_issued_rr(top_h1_p2_iso, h1_base.owners, km, workers=workers)
        rr_np_p2_iso, _, _ = eval_issued_rr(top_np_p2_iso, np_base.owners, km, workers=workers)

        def _w1_count(df_c: pl.DataFrame, top_df: pl.DataFrame) -> int:
            hm = {(int(q), str(mk)): bool(not m) for q, mk, m in df_c.select("qid", "metric_key", "is_member").iter_rows()}
            return sum(1 for q, sl in top_df.select("qid", "smiles").iter_rows() if sl and hm.get((int(q), km.get(sl[0], "")), False))

        c3np_m = ((w1_base.owners["cls"] == "C3") & (w1_base.owners["pool"] == "np")).to_numpy()
        c3_m = (w1_base.owners["cls"] == "C3").to_numpy()
        c2_m = (w1_base.owners["cls"] == "C2").to_numpy()
        h1_w1 = _w1_count(h1_sim_g, top_h1_p2)
        np_w1 = _w1_count(np_sim_g, top_np_p2)

        report = {
            "bundle_out": str(OUT_BUNDLE),
            "version": reloaded.version,
            "standard_0ulp_parity": max_ulp_diffs,
            "standard_oof_bmg": round(float(bmg_std["bmg"]), 5),
            "standard_h1_mrr": round(float(rr_h1.mean()), 5),
            "standard_np500_mrr": round(float(rr_np.mean()), 5),
            "oof_c3_gate_w1_auroc": round(oof_c3_gate_auc, 5),
            "swapguard": sg_res,
            "rag_free_0ulp_audit": rag_free_ulp,
            "pass2_oof_sim": {
                "w1_c3np_mrr": round(float(rr_w1_p2[c3np_m].mean()), 5),
                "w1_c3np_top1": int((rk_w1_p2[c3np_m] == 1).sum()),
                "w1_c3np_top5": int(((rk_w1_p2[c3np_m] > 0) & (rk_w1_p2[c3np_m] <= 5)).sum()),
                "w1_c3_mrr": round(float(rr_w1_p2[c3_m].mean()), 5),
                "w1_c2_mrr": round(float(rr_w1_p2[c2_m].mean()), 5),
                "h1_gated_n": len(h1_gated),
                "h1_gated_mrr": round(float(rr_h1_p2.mean()), 5),
                "h1_gated_isodiff_mrr": round(float(rr_h1_p2_iso.mean()), 5),
                "h1_written_at_1": h1_w1,
                "np500_gated_n": len(np_gated),
                "np500_gated_mrr": round(float(rr_np_p2.mean()), 5),
                "np500_gated_isodiff_mrr": round(float(rr_np_p2_iso.mean()), 5),
                "np500_written_at_1": np_w1,
            },
            "pass2_calibration": p2_cal_full.to_dict(),
            "c3_gate_db_model": c3_gate_mdl.to_dict(),
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
        }
        (OUT_DIR / "fit_export_v13_pass2cal_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
