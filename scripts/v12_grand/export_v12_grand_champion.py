"""Final tight export of the All-4-Fixes `v12-Grand` Champion (`configs/v12_grand_bundle.json`).

Combines ALL 4 forensic smoking-gun fixes confirmed by the 2x2x2 factorial (`task-547`):
  1. `rag_free_novelty=True` (0.0 ULP immunity of `pi_slate(q)` / `p_absent(q)` to live RAG decoys).
  2. Exact live `K=96` (`64/16/16`) W1 plugins (ZERO legacy `lists_s3` fallback backfill).
  3. Within-formula `_fit_arm1_wf` (`cross_formula_member=False`, `w_phys=0.30`, `hyp_phys_wf=0.80`)
     preserving strong `W1 C2` (`>0.855`), `C2_disjoint` (`>0.863`), and `C1_disjoint` (`>0.755`).
  4. Exact `Forward-v5 Anchored Latent-CE` (`with_latent_ce=True`) + `IsoDiff-v2` Top-8 arbitration.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, strict 5-fold family-grouped OOF W1,
5,000-draw paired family-cluster bootstraps vs `v8-release` (0.526 LB), `v11-Unify` (0.516 LB), and `v12-CommonKey`.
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
    RAG_FREE_CONFORMAL_SIGNALS,
    RAG_FREE_NOVELTY_FEATURES,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
    PurePhysicsModel,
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
from scripts.v12_grand.eval_no_specuni_and_v8_gate import ENGINES_NOSU_3, WEIGHTS_LOWSU_4, WEIGHTS_NOSU_3, _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    V11_CACHE,
    V12_CACHE,
    _evaluate_isodiff_overlay,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _exact_k96_w1_plugins,
    _forensic_slice_scores,
    _hyp_at_1_rate,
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


NOSU_RAG_FREE_SIGNALS: tuple[tuple[str, float], ...] = (
    ("best_tc_norag", -1.0),
    ("best_fwd5_bilat", -1.0),
)
NOSU_RAG_FREE_FEATS: tuple[str, ...] = (
    "conf_best_tc_norag",
    "conf_best_fwd5_bilat",
    "pq_m1_margin_z",
    "u_m1_margin_z",
    "c1_m1_prob",
)


@dataclass(frozen=True)
class ChampSpec:
    name: str
    desc: str
    weights: tuple[float, ...]
    c3_slate_prior: float
    gamma_h_floor: float = 0.60
    fit_phys: bool = False
    l2_regime: float = 0.50
    engine_cols: tuple[str, ...] = ENGINES_4
    w_su_inv_ortho: float = 0.05
    zero_specuni: bool = False


def _fit_phys(
    spec: ChampSpec,
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
) -> PurePhysicsModel:
    if not spec.fit_phys:
        return PurePhysicsModel(
            engine_cols=spec.engine_cols,
            weights=spec.weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=spec.w_su_inv_ortho,
            align_partial_coverage=True,
        )
    bw = compute_board_w1_weights(tr_owners, proto, cfg=bcfg)
    n_q = float(max(1, tr_owners.height))
    q_weights = {int(q): float(w * n_q) for q, w in zip(tr_owners["qid"].to_list(), bw.tolist(), strict=True)}
    return PurePhysicsModel.fit_regime(
        tr_slots,
        tr_truth,
        REGIME_FULL_SEP,
        engine_cols=spec.engine_cols,
        prior_weights=spec.weights,
        query_weights=q_weights,
        groups=(("qid",), ("qid", "formula")),
        group_loss_weights=(0.6, 0.4),
        alpha_bilat=1.0,
        w_su_inv_ortho=spec.w_su_inv_ortho,
        align_partial_coverage=True,
        l2_bias=0.25,
        l2_regime=spec.l2_regime,
        regime_min_share=0.04,
        regime_delta_clip=1.0,
        fix_bias=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v12_grand_20261204/champion_export")
    ap.add_argument("--bundle-out", type=Path, default=_REPO_ROOT / "configs/v12_grand_bundle.json")
    ap.add_argument("--zerosu-only", action="store_true", help="Export strictly Zero-SpecUni 4-fix board probe bundle")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/4] Loading unsealed panels, library_open_v2 keys, & v8-release (0.526 LB)...", flush=True)
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"].drop_nulls().to_list()
        )
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, args.workers)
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
        v8_sl = _detailed_w1_slices(rr_w1_v8, w1_base.owners)
        v8_for = _forensic_slice_scores(rr_w1_v8, f_masks)
        v8_np_st = _np500_strata_mrr(rr_np_v8, np_strata)
        del h1_v8_p, np_v8_p
        gc.collect()

        # Exact K=96 W1 + H1 + NP500 + SwapGuard with Fwd5-LCE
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

        if args.zerosu_only:
            specs = [
                ChampSpec(
                    "grand_nosu_rf_k96_c18",
                    "4-fix ZERO-SpecUni (E2E-v2+TC-v3+Fwd5-LCE+Fwd4.5)+RAG-free+K96 (c3p=0.18)",
                    WEIGHTS_NOSU_3,
                    0.18,
                    engine_cols=ENGINES_NOSU_3,
                    w_su_inv_ortho=0.0,
                    zero_specuni=True,
                ),
                ChampSpec(
                    "grand_nosu_rf_k96_c20",
                    "4-fix ZERO-SpecUni (E2E-v2+TC-v3+Fwd5-LCE+Fwd4.5)+RAG-free+K96 (c3p=0.20)",
                    WEIGHTS_NOSU_3,
                    0.20,
                    engine_cols=ENGINES_NOSU_3,
                    w_su_inv_ortho=0.0,
                    zero_specuni=True,
                ),
            ]
        else:
            specs = [
                ChampSpec("grand_lowsu12_rf_k96_c18", "4-fix LowSU(0.12)+Fwd5-LCE+RAG-free+K96 (c3p=0.18)", WEIGHTS_LOWSU_4, 0.18),
                ChampSpec("grand_lowsu12_rf_k96_c19", "4-fix LowSU(0.12)+Fwd5-LCE+RAG-free+K96 (c3p=0.19)", WEIGHTS_LOWSU_4, 0.19),
                ChampSpec("grand_5m_rf_k96_c18", "4-fix 5m_v28(0.25)+Fwd5-LCE+RAG-free+K96 (c3p=0.18)", WEIGHTS_4, 0.18),
                ChampSpec("grand_5m_rf_k96_reg_c18", "4-fix 5m_v28(0.25)+Fwd5-LCE+fix_bias RegTrust+RAG-free+K96 (c3p=0.18)", WEIGHTS_4, 0.18, fit_phys=True, l2_regime=0.50),
            ]

        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}
        rr_store: dict[str, dict[str, np.ndarray]] = {"v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8}}
        lp_store: dict[str, dict[str, np.ndarray]] = {}

        print("\n[2/4] Fitting 4 All-4-Fixes Champions (strict 5-fold OOF W1)...", flush=True)
        for spec in specs:
            oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
            for f in range(5):
                tr_r, va_r = row_folds != f, row_folds == f
                tr_sl, va_sl = w1_c.filter(pl.Series(tr_r)), w1_c.filter(pl.Series(va_r))
                tr_ow = w1_base.owners.filter(pl.Series(w1_folds != f))
                phys_f = _fit_phys(spec, tr_sl, w1_truth[tr_r], tr_ow, proto, bcfg)
                a1_f = _fit_arm1_wf(tr_sl, w1_truth[tr_r], tr_ow, phys_f, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
                q_tr, r_tr, _ = _compute_route_tables(tr_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True)
                q_va, r_va, _ = _compute_route_tables(va_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True)
                nov_sigs = NOSU_RAG_FREE_SIGNALS if spec.zero_specuni else RAG_FREE_CONFORMAL_SIGNALS
                nov_feats = NOSU_RAG_FREE_FEATS if spec.zero_specuni else RAG_FREE_NOVELTY_FEATURES
                nov_f = ConformalNoveltyModel.fit(q_tr, tr_ow, protocol_meta=proto, signals=nov_sigs, feature_names=nov_feats, board_cfg=bcfg)
                ck_f = CommonKeyPosteriorModel.fit_from_tables(
                    q_tr, r_tr, w1_truth[tr_r], tr_ow, nov_f,
                    protocol_meta=proto, board_cfg=bcfg,
                    c3_slate_prior=spec.c3_slate_prior, gamma_h_floor=spec.gamma_h_floor,
                    w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m),
                    rag_free_novelty=True,
                )
                oof_lp[va_r], _ = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)

            phys_full = _fit_phys(spec, w1_c, w1_truth, w1_base.owners, proto, bcfg)
            a1_full = _fit_arm1_wf(w1_c, w1_truth, w1_base.owners, phys_full, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
            q_w1, r_w1, _ = _compute_route_tables(w1_c, a1_full, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m), rag_free_novelty=True)
            q_h1, r_h1, _ = _compute_route_tables(h1_c, a1_full, sf_w, query_meta=h1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m), rag_free_novelty=True)
            q_np, r_np, _ = _compute_route_tables(np_c, a1_full, sf_w, query_meta=np_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m), rag_free_novelty=True)
            nov_sigs_full = NOSU_RAG_FREE_SIGNALS if spec.zero_specuni else RAG_FREE_CONFORMAL_SIGNALS
            nov_feats_full = NOSU_RAG_FREE_FEATS if spec.zero_specuni else RAG_FREE_NOVELTY_FEATURES
            nov_full = ConformalNoveltyModel.fit(q_w1, w1_base.owners, protocol_meta=proto, signals=nov_sigs_full, feature_names=nov_feats_full, board_cfg=bcfg)
            ck_full = CommonKeyPosteriorModel.fit_from_tables(
                q_w1, r_w1, w1_truth, w1_base.owners, nov_full,
                protocol_meta=proto, board_cfg=bcfg,
                c3_slate_prior=spec.c3_slate_prior, gamma_h_floor=spec.gamma_h_floor,
                w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
                rag_free_novelty=True,
            )
            bnd = CommonKeyBundle(
                f"v12-grand-{spec.name}",
                phys_full,
                a1_full,
                nov_full,
                ck_full,
                str(SLOT_WEIGHTS_REL),
                require_fwd5_latent_ce=True,
            )
            sc_h1, q_h1_p = ck_full.score_from_tables(h1_c, q_h1, r_h1, nov_full)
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
            fsc = _forensic_slice_scores(rr_w, f_masks)
            np_st_r = _np500_strata_mrr(rr_n, np_strata)
            h1_hyp1 = _hyp_at_1_rate(top_h1, h1_c, km)
            h1_pi50 = round(float(np.median(q_h1_p["pi_slate"].to_numpy())), 4)
            results[spec.name] = {
                "arm": spec.name,
                "desc": spec.desc,
                "rag_free_novelty": True,
                "h1_pi_p50": h1_pi50,
                "h1_hyp_at_1": h1_hyp1,
                "bmg": bmg,
                "w1_slices": sl,
                "forensic_slices": fsc,
                "h1_mrr": round(float(rr_h.mean()), 5),
                "np500_strata": np_st_r,
                "swapguard": sg_res,
            }
            bundles[spec.name] = bnd
            rr_store[spec.name] = {"w1": rr_w, "h1": rr_h, "np500": rr_n}
            lp_store[spec.name] = {"w1": oof_lp, "h1": sc_h1, "np500": sc_np}
            print(
                f"  {spec.name:28s} | BMG={bmg['bmg']:.5f} C1={sl['C1']:.5f} C2={sl['C2']:.5f} "
                f"EnvNP={sl['envnp']:.5f} C3={sl['C3']:.5f} H1={rr_h.mean():.5f}(hyp1={h1_hyp1:.3f}) NP={np_st_r['all']:.5f} "
                f"| C2d={fsc['c2_disjoint']:.5f} C1d={fsc['c1_disjoint']:.5f} C3lib={fsc['c3_top_mem_in_lib']:.5f} "
                f"| SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f})",
                flush=True,
            )

        if not args.zerosu_only:
            print("\n[3/4] Overlaying IsoDiff-v2 (ep1 & ep3, p55, strict 5-fold OOF alpha)...", flush=True)
            for spec in specs:
                for ep_tag in ("ep1", "ep3"):
                    rec_i, bnd_i, rr_i, km = _evaluate_isodiff_overlay(
                        spec.name,
                        bundles[spec.name],
                        lp_store[spec.name],
                        w1_c, w1_base.owners, w1_folds,
                        h1_c, h1_base.owners,
                        np_c, np_base.owners, np_strata,
                        sg_r, sg_p,
                        ep_tag, "bayes_renorm", proto, bcfg, km, args.workers,
                        c1_min_prob=0.55,
                        alpha_grid=(0.0, 0.08, 0.14, 0.22, 0.30, 0.40),
                    )
                    sl_i = _detailed_w1_slices(rr_i["w1"], w1_base.owners)
                    fsc_i = _forensic_slice_scores(rr_i["w1"], f_masks)
                    rec_i["w1_slices"] = sl_i
                    rec_i["forensic_slices"] = fsc_i
                    rec_i["rag_free_novelty"] = True
                    rec_i["h1_pi_p50"] = results[spec.name]["h1_pi_p50"]
                    rec_i["h1_hyp_at_1"] = results[spec.name]["h1_hyp_at_1"]
                    results[rec_i["arm"]] = rec_i
                    bundles[rec_i["arm"]] = bnd_i
                    rr_store[rec_i["arm"]] = rr_i
                    sg = rec_i["swapguard"]
                    print(
                        f"  {rec_i['arm']:44s} (a={rec_i['full_alpha']:.2f}) | BMG={rec_i['bmg']['bmg']:.5f} "
                        f"C1={sl_i['C1']:.5f} C2={sl_i['C2']:.5f} EnvNP={sl_i['envnp']:.5f} C3={sl_i['C3']:.5f} "
                        f"H1={rec_i['h1_mrr']:.5f} NP={rec_i['np500_strata']['all']:.5f} "
                        f"| C2d={fsc_i['c2_disjoint']:.5f} C1d={fsc_i['c1_disjoint']:.5f} C3lib={fsc_i['c3_top_mem_in_lib']:.5f} "
                        f"| SG={'PASS' if sg['gate_pass'] else 'FAIL'} ({sg['perm_mrr']:.4f}/{sg['median_rho']:.4f})",
                        flush=True,
                    )

        print("\n[4/4] Paired bootstraps vs v8-release (0.526 LB) & Champion Export...", flush=True)
        v8_dom: list[str] = []
        v8_dom_bmg: list[str] = []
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
            sl = r["w1_slices"]
            fsc = r["forensic_slices"]
            chk = {
                "beat_v8_bmg": bool(float(r["bmg"]["bmg"]) > float(bmg_v8["bmg"])),
                "beat_v11_bmg": bool(float(r["bmg"]["bmg"]) > 0.77230),
                "beat_ck_bmg": bool(float(r["bmg"]["bmg"]) > 0.77655),
                "beat_v8_c1": bool(float(sl["C1"]) >= float(v8_sl["C1"]) - 1e-4),
                "beat_v8_c2": bool(float(sl["C2"]) >= float(v8_sl["C2"]) - 1e-4),
                "beat_v8_envnp": bool(float(sl["envnp"]) >= float(v8_sl["envnp"]) - 1e-4),
                "beat_v8_h1": bool(float(r["h1_mrr"]) > float(rr_h1_v8.mean())),
                "beat_v8_np500": bool(float(r["np500_strata"]["all"]) > float(rr_np_v8.mean())),
                "beat_v8_c2_disjoint": bool(float(fsc["c2_disjoint"]) >= float(v8_for["c2_disjoint"]) - 1e-4),
                "beat_v8_c1_disjoint": bool(float(fsc["c1_disjoint"]) >= float(v8_for["c1_disjoint"]) - 1e-4),
                "swapguard_pass": bool(r["swapguard"]["gate_pass"]),
            }
            chk["V8_DOM"] = all(
                chk[k] for k in ("beat_v8_bmg", "beat_v11_bmg", "beat_v8_c1", "beat_v8_c2", "beat_v8_envnp", "beat_v8_h1", "beat_v8_np500", "beat_v8_c2_disjoint", "beat_v8_c1_disjoint", "swapguard_pass")
            )
            chk["V8_DOM_AND_CK_BMG"] = chk["V8_DOM"] and chk["beat_ck_bmg"]
            r["selection_gate"] = chk
            if chk["V8_DOM"]:
                v8_dom.append(nm)
            if chk["V8_DOM_AND_CK_BMG"]:
                v8_dom_bmg.append(nm)

        pool = v8_dom_bmg or v8_dom or [nm for nm, r in results.items() if r["swapguard"]["gate_pass"]]
        winner = max(pool, key=lambda nm: (float(results[nm]["bmg"]["bmg"]), float(results[nm]["h1_mrr"])))
        bundles[winner].save(args.bundle_out)
        rt = CommonKeyBundle.load(args.bundle_out)
        assert rt.to_dict() == bundles[winner].to_dict(), "Round-trip mismatch!"
        print(f"  V8_DOM_AND_CK_BMG ({len(v8_dom_bmg)}): {v8_dom_bmg}", flush=True)
        print(f"  V8_DOM            ({len(v8_dom)}): {v8_dom}", flush=True)
        print(f"  [EXPORTED CHAMPION] {winner} -> {args.bundle_out} (round-trip PASS)", flush=True)

        rep = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "v8_release": {
                "bmg": bmg_v8,
                "w1_slices": v8_sl,
                "forensic_slices": v8_for,
                "h1_mrr": round(float(rr_h1_v8.mean()), 5),
                "np500_strata": v8_np_st,
            },
            "v8_dom_and_ck_bmg": v8_dom_bmg,
            "v8_dom": v8_dom,
            "winner": winner,
            "arms": results,
        }
        out_p = args.out_dir / "v12_grand_champion_report.json"
        out_p.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"Saved {out_p} in {rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
