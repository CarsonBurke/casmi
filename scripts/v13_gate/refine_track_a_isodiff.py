"""Focused Track A Refinement: Within-Channel (`bayes_renorm` vs `slot_reorder`),
Cross-Channel-Only `ce0_scale` Hybrid Gate, & Wider OOF `alpha` Grid (100% CPU, ZERO GPU).

Strict 5-fold family-grouped OOF on W1 + zero-shot H1 + NP500 + SwapGuard + 5,000-draw
paired family-cluster bootstraps vs BOTH `v8_release` (0.526 LB) and `v12_grand_base`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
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
    IsoDiffArbitrationConfig,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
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
    _load_np500_strata,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _eval_swapguard_with_isodiff,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _exact_k96_w1_plugins,
    _forensic_slice_scores,
    _hyp_at_1_rate,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)
from scripts.v13_gate.eval_v13_isodiff_and_c1_gate import (  # noqa: E402
    _fit_commonkey_oof_and_full,
    _rescues_harms,
)

GRID_STD: tuple[float, ...] = (0.0, 0.08, 0.14, 0.22, 0.30, 0.40)
GRID_WIDE: tuple[float, ...] = (0.0, 0.14, 0.22, 0.30, 0.40, 0.55, 0.70, 0.90)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v13_c1_isodiff_gate_20261204")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/3] Loading panels & fitting baseline v12-Grand (`grand_5m_rf_k96_c18`)...", flush=True)
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        w1_cls = w1_base.owners["cls"].to_numpy()

        # v8-release (0.526 LB)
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
        del h1_v8_p, np_v8_p
        gc.collect()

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
        sg_r_base, sg_p_base, _ = load_swapguard_tables(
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
        sg_r_base = _attach_acq_features(sg_r_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq)
        sg_p_base = _attach_acq_features(sg_p_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq)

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
        sg_r = _attach_fwd5_lce(sg_r_base.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_right.parquet")
        sg_p = _attach_fwd5_lce(sg_p_base.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_perm.parquet")

        w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
        h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
        np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
        w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, args.workers)
        row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)

        base_bnd, base_lps, base_qpreds, _ = _fit_commonkey_oof_and_full(
            w1_c, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
            h1_c, h1_qmeta, np_c, np_qmeta, sf_w, proto, bcfg,
            version="v12-grand-grand_5m_rf_k96_c18",
        )
        top_w1_b, km = issue_top25_from_scores(w1_c, base_lps["w1"], km, workers=args.workers)
        top_h1_b, km = issue_top25_from_scores(h1_c, base_lps["h1"], km, workers=args.workers)
        top_np_b, km = issue_top25_from_scores(np_c, base_lps["np500"], km, workers=args.workers)
        rr_w1_b, _, km = eval_issued_rr(top_w1_b, w1_base.owners, km, workers=args.workers)
        rr_h1_b, _, km = eval_issued_rr(top_h1_b, h1_base.owners, km, workers=args.workers)
        rr_np_b, _, km = eval_issued_rr(top_np_b, np_base.owners, km, workers=args.workers)

        rr_store = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
            "v12_grand_base": {"w1": rr_w1_b, "h1": rr_h1_b, "np500": rr_np_b},
        }
        w1_bw = compute_board_w1_weights(w1_base.owners, proto, cfg=bcfg)

        print("\n[2/3] Sweeping Track A refined arms (strict 5-fold OOF alpha, cross-only ce0_scale)...", flush=True)
        arms_spec = [
            # (name, ep, mode, within_ch, cc_pi, cc_gate, ce0_scale, c1_p, grid)
            ("wc_ep1_p35_wide", "ep1", "bayes_renorm", True, None, 0.85, 1.0, 0.35, GRID_WIDE),
            ("wc_ep3_p35_wide", "ep3", "bayes_renorm", True, None, 0.85, 1.0, 0.35, GRID_WIDE),
            ("wc_ep1_p35_reord", "ep1", "slot_reorder", True, None, 0.85, 1.0, 0.35, GRID_WIDE),
            ("wc_ep3_p35_reord", "ep3", "slot_reorder", True, None, 0.85, 1.0, 0.35, GRID_WIDE),
            ("hyb_ep1_p35_std", "ep1", "bayes_renorm", True, 0.50, 0.85, 0.33, 0.35, GRID_STD),
            ("hyb_ep1_p35_wide", "ep1", "bayes_renorm", True, 0.50, 0.85, 0.33, 0.35, GRID_WIDE),
            ("hyb_ep3_p35_std", "ep3", "bayes_renorm", True, 0.50, 0.85, 0.33, 0.35, GRID_STD),
            ("hyb_ep3_p35_wide", "ep3", "bayes_renorm", True, 0.50, 0.85, 0.33, 0.35, GRID_WIDE),
            ("hyb_ep1_p50_wide", "ep1", "bayes_renorm", True, 0.50, 0.85, 0.33, 0.50, GRID_WIDE),
            ("hyb_ep3_p50_wide", "ep3", "bayes_renorm", True, 0.50, 0.85, 0.33, 0.50, GRID_WIDE),
        ]

        iso_cache: dict[str, tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]] = {}
        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}

        for nm, ep_tag, mode, wc, cc_pi, cc_g, ce0, c1p, grid in arms_spec:
            if ep_tag not in iso_cache:
                ev_dir = check_unsealed(ISODIFF_DIR / f"eval_{ep_tag}_full")
                w1_i, _ = _attach_isodiff_scores(w1_c, ev_dir / "w1_isodiff.parquet")
                h1_i, _ = _attach_isodiff_scores(h1_c, ev_dir / "h1_isodiff.parquet")
                np_i, _ = _attach_isodiff_scores(np_c, ev_dir / "np500_isodiff.parquet")
                iso_cache[ep_tag] = (w1_i, h1_i, np_i)
            w1_iso, h1_iso, np_iso = iso_cache[ep_tag]

            rr_by_a: dict[float, np.ndarray] = {}
            for a in grid:
                cfg_a = IsoDiffArbitrationConfig(
                    enabled=(a > 0.0), alpha=float(a), mode=mode, score_col="iso_gate_delta",
                    top_k=8, protect_c1=True, c1_min_prob=float(c1p), ckpt_tag=f"{ep_tag}_v4clean",
                    within_channel=wc, cross_channel_min_pi=cc_pi, cross_channel_min_gate=cc_g, ce0_scale=ce0,
                )
                lp_a, _ = apply_isodiff_v2_arbitration(w1_iso, base_lps["w1"], cfg_a, q_pred=base_qpreds["w1"])
                top_a, km = issue_top25_from_scores(w1_iso, lp_a, km, workers=args.workers)
                rr_a, _, km = eval_issued_rr(top_a, w1_base.owners, km, workers=args.workers)
                rr_by_a[a] = rr_a

            oof_rr = np.zeros(w1_base.owners.height, dtype=np.float64)
            fold_alphas = []
            for f in range(5):
                tr_q, va_q = w1_folds != f, w1_folds == f
                best_a = max(grid, key=lambda a: float(np.sum(w1_bw[tr_q] * rr_by_a[a][tr_q])))
                fold_alphas.append(float(best_a))
                oof_rr[va_q] = rr_by_a[best_a][va_q]

            full_alpha = max(grid, key=lambda a: float(np.sum(w1_bw * rr_by_a[a])))
            cfg_full = IsoDiffArbitrationConfig(
                enabled=(full_alpha > 0.0), alpha=float(full_alpha), mode=mode, score_col="iso_gate_delta",
                top_k=8, protect_c1=True, c1_min_prob=float(c1p), ckpt_tag=f"{ep_tag}_v4clean",
                within_channel=wc, cross_channel_min_pi=cc_pi, cross_channel_min_gate=cc_g, ce0_scale=ce0,
            )
            lp_h1, d_h1 = apply_isodiff_v2_arbitration(h1_iso, base_lps["h1"], cfg_full, q_pred=base_qpreds["h1"])
            lp_np, d_np = apply_isodiff_v2_arbitration(np_iso, base_lps["np500"], cfg_full, q_pred=base_qpreds["np500"])
            top_h1, km = issue_top25_from_scores(h1_iso, lp_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_iso, lp_np, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)

            ev_dir = check_unsealed(ISODIFF_DIR / f"eval_{ep_tag}_full")
            sg_res = _eval_swapguard_with_isodiff(
                base_bnd.pure_physics, sg_r, sg_p,
                ev_dir / "sg_right_isodiff.parquet", ev_dir / "sg_perm_isodiff.parquet",
                alpha=float(full_alpha), score_col="iso_gate_delta",
            )
            bmg = compute_bmg_scalar(w1_rr=oof_rr, w1_owners=w1_base.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg)
            sl = _detailed_w1_slices(oof_rr, w1_base.owners)
            fsc = _forensic_slice_scores(oof_rr, f_masks)
            np_st_r = _np500_strata_mrr(rr_np, np_strata)
            rh = {
                "h1": _rescues_harms(rr_h1, rr_h1_b),
                "w1_c1": _rescues_harms(oof_rr, rr_w1_b, w1_cls == "C1"),
                "w1_c2": _rescues_harms(oof_rr, rr_w1_b, w1_cls == "C2"),
                "w1_c3": _rescues_harms(oof_rr, rr_w1_b, w1_cls == "C3"),
                "np500": _rescues_harms(rr_np, rr_np_b),
            }
            gv8 = evaluate_board_matched_gate(
                w1_rr=oof_rr, w1_owners=w1_base.owners, h1_rr=rr_h1, h1_owners=h1_base.owners,
                np500_rr=rr_np, np500_owners=np_base.owners, swapguard=sg_res,
                baseline=rr_store["v8_release"], protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            gv12 = evaluate_board_matched_gate(
                w1_rr=oof_rr, w1_owners=w1_base.owners, h1_rr=rr_h1, h1_owners=h1_base.owners,
                np500_rr=rr_np, np500_owners=np_base.owners, swapguard=sg_res,
                baseline=rr_store["v12_grand_base"], protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            results[nm] = {
                "arm": nm,
                "cfg": cfg_full.to_dict(),
                "fold_alphas": fold_alphas,
                "full_alpha": float(full_alpha),
                "bmg": bmg,
                "w1_slices": sl,
                "forensic_slices": fsc,
                "h1_mrr": round(float(rr_h1.mean()), 5),
                "h1_hyp_at_1": _hyp_at_1_rate(top_h1, h1_iso, km),
                "np500_strata": np_st_r,
                "swapguard": sg_res,
                "h1_diag": d_h1,
                "np_diag": d_np,
                "vs_base_rh": rh,
                "gate_vs_v8": gv8,
                "gate_vs_v12_grand": gv12,
            }
            bundles[nm] = CommonKeyBundle(
                version=f"v13-{nm}",
                pure_physics=base_bnd.pure_physics,
                arm1_within_formula=base_bnd.arm1_within_formula,
                novelty_model=base_bnd.novelty_model,
                common_key_posterior=base_bnd.common_key_posterior,
                slot_fill_weights_rel=base_bnd.slot_fill_weights_rel,
                isodiff_arbitration=cfg_full,
                require_fwd5_latent_ce=True,
            )
            d12 = gv12["paired_vs_base"]
            d8 = gv8["paired_vs_base"]
            print(
                f"  {nm:18s} (a={full_alpha:.2f}, f={fold_alphas}) | "
                f"BMG={bmg['bmg']:.5f} ({d12['bmg']['delta']:+.5f} [{d12['bmg']['ci95'][0]:+.5f},{d12['bmg']['ci95'][1]:+.5f}]) "
                f"C1={sl['C1']:.5f}({rh['w1_c1']['r1_rescues']}:{rh['w1_c1']['r1_harms']}) "
                f"C2={sl['C2']:.5f} C3={sl['C3']:.5f} "
                f"H1={rr_h1.mean():.5f}({d12['h1']['delta']:+.5f} [{d12['h1']['ci95'][0]:+.5f},{d12['h1']['ci95'][1]:+.5f}], {rh['h1']['rescues']}:{rh['h1']['harms']} r1={rh['h1']['r1_rescues']}:{rh['h1']['r1_harms']}) "
                f"NP={np_st_r['all']:.5f}({d12['np500']['delta']:+.5f}) "
                f"| vs v8 BMG {d8['bmg']['delta']:+.5f} [{d8['bmg']['ci95'][0]:+.5f},{d8['bmg']['ci95'][1]:+.5f}] "
                f"| SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f})",
                flush=True,
            )

        # Save winning bundle to out_dir for inspection
        best_nm = max(
            [nm for nm, r in results.items() if r["swapguard"]["gate_pass"]],
            key=lambda nm: (float(results[nm]["bmg"]["bmg"]), float(results[nm]["h1_mrr"])),
        )
        bundles[best_nm].save(args.out_dir / f"v13_{best_nm}_bundle.json")
        print(f"\n[3/3] Best Track A arm: {best_nm} (saved to {args.out_dir / f'v13_{best_nm}_bundle.json'})", flush=True)
        out_p = args.out_dir / "v13_track_a_refinement_report.json"
        out_p.write_text(json.dumps({"wall_s": round(time.monotonic() - t0, 2), "usage": scope.report(), "best_arm": best_nm, "arms": results}, indent=2) + "\n")
        print(f"Saved {out_p} in {round(time.monotonic() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
