"""Focused Pass-3 finalist refinement for `v12-Grand` (strict 5-fold family-grouped OOF W1
+ zero-shot BMG/H1/NP500/SwapGuard, ZERO sealed H2).

Tests the 5 sharpest hypotheses from Pass 1 & Pass 2:
  1. `v12_commonkey_ref` + `IsoDiff-v2` (`ep1` & `ep3`, `c1_min_prob in {0.80, 0.55}`).
  2. `ck_5m_lce_step_static` (`EnvNP 0.86814`, `C2 0.86123`) + `IsoDiff-v2` (`ep1` & `ep3`).
  3. `ck_5m_lce_reg_fixb` (`fix_bias=True, l2_regime=0.50`, anchoring prior `[0.25,0.25,0.10,0.40]`
     so RegimeTrust boosts `NP500`/`H1` without dragging `EnvNP`!) + `IsoDiff-v2` (`ep1` & `ep3`).
  4. `ck_5m_lce_step_reg_fixb` (`+ E2E-v2 stepped`, `fix_bias=True, l2_regime=0.50`) + `IsoDiff-v2`.
  5. `ck_6m_v29_lce_step_reg_fixb` (`6m_v29 + Fwd5-LCE + step + fix_bias=True`) + `IsoDiff-v2`.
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
    PurePhysicsModel,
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
    _eval_swapguard,
    _load_np500_strata,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    V11_CACHE,
    V12_CACHE,
    _evaluate_isodiff_overlay,
    _np500_strata_mrr,
    _splice_e2e_stepped,
    _w1_slice_summary,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    ENGINES_4,
    REGIME_FULL_SEP,
    SEV2_6M_V29_SWAP_NAMES,
    WEIGHTS_4,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)


@dataclass(frozen=True)
class FinalistSpec:
    name: str
    desc: str
    specuni_tag: str
    use_fwd5_lce: bool
    use_e2e_stepped: bool
    fit_phys: bool = False
    fix_bias: bool = True
    l2_regime: float = 0.50
    regime_features: tuple[str, ...] = REGIME_FULL_SEP


def _fit_phys(
    spec: FinalistSpec,
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
) -> PurePhysicsModel:
    if not spec.fit_phys:
        return PurePhysicsModel(
            engine_cols=ENGINES_4,
            weights=WEIGHTS_4,
            alpha_bilat=1.0,
            w_su_inv_ortho=0.05,
            align_partial_coverage=True,
        )
    bw = compute_board_w1_weights(tr_owners, proto, cfg=bcfg)
    n_q = float(max(1, tr_owners.height))
    q_weights = {int(q): float(w * n_q) for q, w in zip(tr_owners["qid"].to_list(), bw.tolist(), strict=True)}
    return PurePhysicsModel.fit_regime(
        tr_slots,
        tr_truth,
        spec.regime_features,
        engine_cols=ENGINES_4,
        prior_weights=WEIGHTS_4,
        query_weights=q_weights,
        groups=(("qid",), ("qid", "formula")),
        group_loss_weights=(0.6, 0.4),
        alpha_bilat=1.0,
        w_su_inv_ortho=0.05,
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
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v12_grand_20261204/offline_eval_pass3")
    ap.add_argument("--bundle-out", type=Path, default=_REPO_ROOT / "configs/v12_grand_bundle.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    # Load Pass-2 v11_unify_ref rr arrays? We compute exact gate vs v12_commonkey_ref AND v11_unify_ref
    with Scope() as scope:
        print("[1/4] Loading unsealed panels (ZERO H2)...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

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
        su_tag_names = {"5m_v28": SEV2_5M_V28_NAMES, "6m_v29": SEV2_6M_V29_SWAP_NAMES}

        km: dict[str, str] = {}
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

        specs = [
            FinalistSpec("v12_commonkey_ref", "v12-CommonKey baseline (5m_v28 static)", "5m_v28", False, False, False),
            FinalistSpec("ck_5m_lce_step_static", "5m_v28 + Fwd5-LCE + E2E-v2 step (static)", "5m_v28", True, True, False),
            FinalistSpec("ck_5m_lce_reg_fixb", "5m_v28 + Fwd5-LCE + fix_bias RegimeTrust(L2=0.50)", "5m_v28", True, False, True, True, 0.50),
            FinalistSpec("ck_5m_lce_step_reg_fixb", "5m_v28 + Fwd5-LCE + step + fix_bias RegimeTrust(L2=0.50)", "5m_v28", True, True, True, True, 0.50),
            FinalistSpec("ck_6m_v29_lce_step_reg_fixb", "6m_v29 + Fwd5-LCE + step + fix_bias RegimeTrust(L2=0.50)", "6m_v29", True, True, True, True, 0.50),
        ]

        panel_cache: dict[tuple[str, bool, bool], tuple] = {}
        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}
        rr_store: dict[str, dict[str, np.ndarray]] = {}
        lp_store: dict[str, dict[str, np.ndarray]] = {}

        print("[2/4] Fitting 5 focused base arms (strict 5-fold OOF W1)...", flush=True)
        for spec in specs:
            pkey = (spec.specuni_tag, spec.use_fwd5_lce, spec.use_e2e_stepped)
            if pkey not in panel_cache:
                su_names = su_tag_names[spec.specuni_tag]
                su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, su_names)
                su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, su_names)
                su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, su_names)
                w1_s = _attach_fh_su_basin(w1_plug, V11_CACHE / "fh_w1.parquet", su_w1)
                h1_s = _attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1)
                np_s = _attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np)
                sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=(spec.specuni_tag == "6m_v29"))
                sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=(spec.specuni_tag == "6m_v29"))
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
                tr_slots = w1_c.filter(pl.Series(tr_r))
                va_slots = w1_c.filter(pl.Series(va_r))
                tr_owners = w1_base.owners.filter(pl.Series(tr_q))
                phys_f = _fit_phys(spec, tr_slots, w1_truth[tr_r], tr_owners, proto, bcfg)
                a1_f = _fit_arm1_wf(tr_slots, w1_truth[tr_r], tr_owners, phys_f, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
                q_tr, r_tr, _ = _compute_route_tables(tr_slots, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m))
                q_va, r_va, _ = _compute_route_tables(va_slots, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m))
                nov_f = ConformalNoveltyModel.fit(q_tr, tr_owners, protocol_meta=proto, board_cfg=bcfg)
                ck_f = CommonKeyPosteriorModel.fit_from_tables(
                    q_tr, r_tr, w1_truth[tr_r], tr_owners, nov_f,
                    protocol_meta=proto, board_cfg=bcfg, c3_slate_prior=0.12, gamma_h_floor=0.80,
                    w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m),
                )
                oof_lp[va_r], _ = ck_f.score_from_tables(va_slots, q_va, r_va, nov_f)

            phys_full = _fit_phys(spec, w1_c, w1_truth, w1_base.owners, proto, bcfg)
            a1_full = _fit_arm1_wf(w1_c, w1_truth, w1_base.owners, phys_full, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
            q_w1, r_w1, _ = _compute_route_tables(w1_c, a1_full, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m))
            q_h1, r_h1, _ = _compute_route_tables(h1_c, a1_full, sf_w, query_meta=h1_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m))
            q_np, r_np, _ = _compute_route_tables(np_c, a1_full, sf_w, query_meta=np_qmeta, w_fh_member=0.15, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m))
            nov_full = ConformalNoveltyModel.fit(q_w1, w1_base.owners, protocol_meta=proto, board_cfg=bcfg)
            ck_full = CommonKeyPosteriorModel.fit_from_tables(
                q_w1, r_w1, w1_truth, w1_base.owners, nov_full,
                protocol_meta=proto, board_cfg=bcfg, c3_slate_prior=0.12, gamma_h_floor=0.80,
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
            rr_w1, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
            sg_res = _eval_swapguard(phys_full, sg_r, sg_p)
            bmg = compute_bmg_scalar(w1_rr=rr_w1, w1_owners=w1_base.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg)
            rec = {
                "arm": spec.name,
                "desc": spec.desc,
                "specuni_tag": spec.specuni_tag,
                "use_fwd5_lce": spec.use_fwd5_lce,
                "use_e2e_stepped": spec.use_e2e_stepped,
                "bmg": bmg,
                "w1_slices": _w1_slice_summary(rr_w1, w1_base.owners),
                "h1_mrr": round(float(rr_h1.mean()), 5),
                "np500_strata": _np500_strata_mrr(rr_np, np_strata),
                "swapguard": sg_res,
            }
            results[spec.name] = rec
            bundles[spec.name] = bundle
            rr_store[spec.name] = {"w1": rr_w1, "h1": rr_h1, "np500": rr_np}
            lp_store[spec.name] = {"w1": oof_lp, "h1": sc_h1, "np500": sc_np}
            print(
                f"  {spec.name:30s} | BMG={bmg['bmg']:.5f} EnvNP={rec['w1_slices']['envnp']:.5f} "
                f"C2={rec['w1_slices']['C2']:.5f} C3={rec['w1_slices']['C3']:.5f} H1={rec['h1_mrr']:.5f} "
                f"NP500={rec['np500_strata']['all']:.5f} (Na={rec['np500_strata']['has_na']:.5f} CE1={rec['np500_strata']['ce_present']:.5f}) "
                f"| SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f})",
                flush=True,
            )

        print("\n[3/4] Applying IsoDiff-v2 (ep1 & ep3, p80 & p55) on ALL 5 base arms...", flush=True)
        for spec in specs:
            if not results[spec.name]["swapguard"]["gate_pass"]:
                continue
            w1_c, _, h1_c, np_c, sg_r, sg_p = panel_cache[(spec.specuni_tag, spec.use_fwd5_lce, spec.use_e2e_stepped)]
            for ep_tag in ("ep1", "ep3"):
                for c1p in (0.80, 0.55):
                    rec_i, bnd_i, rr_i, km = _evaluate_isodiff_overlay(
                        spec.name,
                        bundles[spec.name],
                        lp_store[spec.name],
                        w1_c, w1_base.owners, w1_folds,
                        h1_c, h1_base.owners,
                        np_c, np_base.owners, np_strata,
                        sg_r, sg_p,
                        ep_tag, "bayes_renorm", proto, bcfg, km, args.workers,
                        c1_min_prob=c1p,
                        alpha_grid=(0.0, 0.08, 0.14, 0.22, 0.30, 0.40),
                    )
                    results[rec_i["arm"]] = rec_i
                    bundles[rec_i["arm"]] = bnd_i
                    rr_store[rec_i["arm"]] = rr_i
                    sg = rec_i["swapguard"]
                    print(
                        f"  {rec_i['arm']:46s} (a={rec_i['full_alpha']:.2f}) | BMG={rec_i['bmg']['bmg']:.5f} "
                        f"EnvNP={rec_i['w1_slices']['envnp']:.5f} C2={rec_i['w1_slices']['C2']:.5f} "
                        f"C3={rec_i['w1_slices']['C3']:.5f} H1={rec_i['h1_mrr']:.5f} "
                        f"NP500={rec_i['np500_strata']['all']:.5f} | SG={'PASS' if sg['gate_pass'] else 'FAIL'} "
                        f"({sg['perm_mrr']:.4f}/{sg['median_rho']:.4f})",
                        flush=True,
                    )

        print("\n[4/4] Paired bootstraps vs v12_commonkey_ref & Strict Selection Gate...", flush=True)
        ck_rr = rr_store["v12_commonkey_ref"]
        ck_bmg = float(results["v12_commonkey_ref"]["bmg"]["bmg"])
        ck_env = float(results["v12_commonkey_ref"]["w1_slices"]["envnp"])
        ck_c3 = float(results["v12_commonkey_ref"]["w1_slices"]["C3"])
        ck_c2 = float(results["v12_commonkey_ref"]["w1_slices"]["C2"])
        ck_h1 = float(results["v12_commonkey_ref"]["h1_mrr"])
        ck_np = float(results["v12_commonkey_ref"]["np500_strata"]["all"])

        strict_all_green: list[str] = []
        strict_pass: list[str] = []
        for nm, r in results.items():
            if nm == "v12_commonkey_ref":
                continue
            rr = rr_store[nm]
            r["gate_vs_ck"] = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=ck_rr,
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            bmg_v = float(r["bmg"]["bmg"])
            env_v = float(r["w1_slices"]["envnp"])
            c3_v = float(r["w1_slices"]["C3"])
            c2_v = float(r["w1_slices"]["C2"])
            h1_v = float(r["h1_mrr"])
            np_v = float(r["np500_strata"]["all"])
            sel = {
                "beat_v11_bmg": bool(bmg_v > 0.77230),
                "beat_ck_bmg": bool(bmg_v > ck_bmg),
                "improve_envnp_vs_ck": bool(env_v >= ck_env - 1e-4),
                "improve_c3_vs_ck": bool(c3_v > ck_c3),
                "improve_h1_vs_ck": bool(h1_v >= ck_h1 - 1e-4),
                "no_material_np500_reg": bool(np_v >= ck_np - 0.0025),
                "no_material_c2_reg": bool(c2_v >= ck_c2 - 0.0020),
                "swapguard_pass": bool(r["swapguard"]["gate_pass"]),
            }
            r["selection_gate"] = sel
            if all(sel.values()):
                strict_all_green.append(nm)
            if (
                sel["beat_v11_bmg"]
                and sel["beat_ck_bmg"]
                and sel["improve_c3_vs_ck"]
                and sel["improve_h1_vs_ck"]
                and sel["no_material_np500_reg"]
                and sel["no_material_c2_reg"]
                and sel["swapguard_pass"]
            ):
                strict_pass.append(nm)

        pool = strict_all_green or strict_pass
        winner = (
            max(
                pool,
                key=lambda nm: (
                    float(results[nm]["bmg"]["bmg"]),
                    float(results[nm]["h1_mrr"]) + float(results[nm]["np500_strata"]["all"]),
                ),
            )
            if pool
            else None
        )
        print(f"  strict_all_green ({len(strict_all_green)}): {strict_all_green}", flush=True)
        print(f"  strict_pass      ({len(strict_pass)}): {strict_pass}", flush=True)
        print(f"  SELECTED WINNER  : {winner}", flush=True)

        if winner is not None:
            bundles[winner].save(args.bundle_out)
            rt = CommonKeyBundle.load(args.bundle_out)
            assert rt.to_dict() == bundles[winner].to_dict(), "Round-trip mismatch!"
            print(f"  [EXPORTED] {winner} -> {args.bundle_out} (round-trip PASS)", flush=True)

        rep = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "strict_all_green": strict_all_green,
            "strict_pass": strict_pass,
            "winner": winner,
            "arms": results,
        }
        out_json = args.out_dir / "v12_grand_pass3_report.json"
        out_json.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"Saved {out_json} in {rep['wall_s']}s", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
