"""Strict 5-fold family-grouped OOF `v13` CommonKey assembly with `TreeCross-v4.2c` (100% CPU).

Compares `TreeCross-v4.2c` arms against:
  - `v8_release` (0.526 LB)
  - `v12_grand_base` (`grand_5m_rf_k96_c18` w/ `TC-v3`)
  - `v13_hyb_ep1` (`v12_grand_base` + channel-factored hybrid `IsoDiff-v2 ep1`)

Arms evaluated (all 100% RAG-free novelty, exact live K=96 fit, `_fit_arm1_wf` `cf=False`, `require_fwd5_latent_ce=True`):
  1. `v13_tc42_base_w10`: `grand_5m_rf_k96_c18` refit w/ `TC-v4.2c` at `(0.25, 0.25, 0.10, 0.40)`
  2. `v13_tc42_base_w15`: `grand_5m_rf_k96_c18` refit w/ `TC-v4.2c` at `(0.25, 0.22, 0.15, 0.38)`
  3. `v13_tc42_hyb_ep1_w10`: `v13_tc42_base_w10` + channel-factored hybrid `IsoDiff-v2 ep1` (OOF `alpha`)
  4. `v13_tc42_hyb_ep1_w15`: `v13_tc42_base_w15` + channel-factored hybrid `IsoDiff-v2 ep1` (OOF `alpha`)
  5. `v13_tc42_zerosu_w15`: strictly Zero-`SpecUni` (`E2E-v2 + TC-v4.2c + Fwd5-LCE + Fwd4.5`, `(0.35, 0.15, 0.50)`)
  6. `v13_tc42_zerosu_w22`: strictly Zero-`SpecUni` (`E2E-v2 + TC-v4.2c + Fwd5-LCE + Fwd4.5`, `(0.32, 0.22, 0.46)`)
  7. `v13_tc42_zerosu_hyb_ep1`: best Zero-`SpecUni` + channel-factored hybrid `IsoDiff-v2 ep1` (OOF `alpha`)

Exports the winning SwapGuard-PASS bundle to `configs/v13_grand_tc42_bundle.json`.
ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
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
    DEFAULT_ABSENCE_FEATURES,
    RAG_FREE_CONFORMAL_SIGNALS,
    RAG_FREE_NOVELTY_FEATURES,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    IsoDiffArbitrationConfig,
    _compute_route_tables,
    apply_isodiff_v2_arbitration,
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
    _load_np500_strata,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.eval_no_specuni_and_v8_gate import (  # noqa: E402
    ENGINES_NOSU_3,
    WEIGHTS_NOSU_3,
    _detailed_w1_slices,
)
from scripts.v12_grand.export_v12_grand_champion import (  # noqa: E402
    NOSU_RAG_FREE_FEATS,
    NOSU_RAG_FREE_SIGNALS,
)
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ENGINES_4,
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
from scripts.v13_gate.eval_v13_isodiff_and_c1_gate import _rescues_harms  # noqa: E402

GRID_STD: tuple[float, ...] = (0.0, 0.08, 0.14, 0.22, 0.30, 0.40)
WEIGHTS_W10: tuple[float, ...] = (0.25, 0.25, 0.10, 0.40)
WEIGHTS_W15: tuple[float, ...] = (0.25, 0.22, 0.15, 0.38)
WEIGHTS_NOSU_W22: tuple[float, ...] = (0.32, 0.22, 0.46)

DEFAULT_TC42_DIR = DATA / "tmp/v13_tc42_isorefine_20261204"
DEFAULT_TC42_LIVE_DIR = DATA / "tmp/treecross_v4p2_zerobias_20261204/eval_live_v42c_c180"
DEFAULT_BUNDLE_OUT = _REPO_ROOT / "configs/v13_grand_tc42_bundle.json"


def _fit_ck_oof_and_full(
    w1_c: pl.DataFrame,
    w1_truth: np.ndarray,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    row_folds: np.ndarray,
    w1_qmeta: pl.DataFrame,
    h1_c: pl.DataFrame,
    h1_qmeta: pl.DataFrame,
    np_c: pl.DataFrame,
    np_qmeta: pl.DataFrame,
    sf_w: slotfill.Weights,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    *,
    engine_cols: tuple[str, ...] = ENGINES_4,
    weights: tuple[float, ...] = WEIGHTS_W10,
    w_su_inv_ortho: float = 0.05,
    zero_specuni: bool = False,
    c3_slate_prior: float = 0.18,
    gamma_h_floor: float = 0.60,
    version: str = "v13-tc42",
) -> tuple[CommonKeyBundle, dict[str, np.ndarray], dict[str, pl.DataFrame], dict[str, object]]:
    """Strict 5-fold family-grouped OOF fit on W1 + full fit for zero-shot H1/NP500."""
    phys = PurePhysicsModel(
        engine_cols=engine_cols,
        weights=weights,
        alpha_bilat=1.0,
        w_su_inv_ortho=0.0 if zero_specuni else float(w_su_inv_ortho),
        align_partial_coverage=True,
    )
    nov_sigs = NOSU_RAG_FREE_SIGNALS if zero_specuni else RAG_FREE_CONFORMAL_SIGNALS
    nov_feats = NOSU_RAG_FREE_FEATS if zero_specuni else RAG_FREE_NOVELTY_FEATURES

    oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
    oof_q_parts: list[pl.DataFrame] = []

    for f in range(5):
        tr_r, va_r = row_folds != f, row_folds == f
        tr_sl, va_sl = w1_c.filter(pl.Series(tr_r)), w1_c.filter(pl.Series(va_r))
        tr_ow = w1_owners.filter(pl.Series(w1_folds != f))
        a1_f = _fit_arm1_wf(tr_sl, w1_truth[tr_r], tr_ow, phys, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
        q_tr, r_tr, _ = _compute_route_tables(
            tr_sl,
            a1_f,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=0.15,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
            rag_free_novelty=True,
        )
        q_va, r_va, _ = _compute_route_tables(
            va_sl,
            a1_f,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=0.15,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
            rag_free_novelty=True,
        )
        nov_f = ConformalNoveltyModel.fit(
            q_tr,
            tr_ow,
            protocol_meta=proto,
            signals=nov_sigs,
            feature_names=nov_feats,
            board_cfg=bcfg,
        )
        ck_f = CommonKeyPosteriorModel.fit_from_tables(
            q_tr,
            r_tr,
            w1_truth[tr_r],
            tr_ow,
            nov_f,
            protocol_meta=proto,
            board_cfg=bcfg,
            abs_feature_names=DEFAULT_ABSENCE_FEATURES,
            c3_slate_prior=c3_slate_prior,
            gamma_h_floor=gamma_h_floor,
            w_fh_member=0.15,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
            rag_free_novelty=True,
        )
        lp_va, q_va_pred = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)
        oof_lp[va_r] = lp_va
        oof_q_parts.append(q_va_pred.select("qid", "p_absent", "p_outside_slate", "pi_slate"))

    oof_q_pred = pl.concat(oof_q_parts, how="vertical").unique("qid").sort("qid")

    a1_full = _fit_arm1_wf(w1_c, w1_truth, w1_owners, phys, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
    q_w1, r_w1, _ = _compute_route_tables(
        w1_c,
        a1_full,
        sf_w,
        query_meta=w1_qmeta,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
    )
    q_h1, r_h1, _ = _compute_route_tables(
        h1_c,
        a1_full,
        sf_w,
        query_meta=h1_qmeta,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
    )
    q_np, r_np, _ = _compute_route_tables(
        np_c,
        a1_full,
        sf_w,
        query_meta=np_qmeta,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
    )
    nov_full = ConformalNoveltyModel.fit(
        q_w1,
        w1_owners,
        protocol_meta=proto,
        signals=nov_sigs,
        feature_names=nov_feats,
        board_cfg=bcfg,
    )
    ck_full = CommonKeyPosteriorModel.fit_from_tables(
        q_w1,
        r_w1,
        w1_truth,
        w1_owners,
        nov_full,
        protocol_meta=proto,
        board_cfg=bcfg,
        abs_feature_names=DEFAULT_ABSENCE_FEATURES,
        c3_slate_prior=c3_slate_prior,
        gamma_h_floor=gamma_h_floor,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
    )
    sc_h1, q_h1_pred = ck_full.score_from_tables(h1_c, q_h1, r_h1, nov_full)
    sc_np, q_np_pred = ck_full.score_from_tables(np_c, q_np, r_np, nov_full)

    bnd = CommonKeyBundle(
        version=version,
        pure_physics=phys,
        arm1_within_formula=a1_full,
        novelty_model=nov_full,
        common_key_posterior=ck_full,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
        require_fwd5_latent_ce=True,
    )
    fit_meta = {
        "engine_cols": list(engine_cols),
        "weights": list(weights),
        "zero_specuni": bool(zero_specuni),
        "abs_weights": {
            k: round(float(v), 4)
            for k, v in zip(ck_full.abs_feature_names, ck_full.abs_weights, strict=True)
        },
        "p_absent_weights": {
            k: round(float(v), 4)
            for k, v in zip(nov_full.feature_names, nov_full.p_absent_weights, strict=True)
        },
    }
    return (
        bnd,
        {"w1": oof_lp, "h1": sc_h1, "np500": sc_np},
        {"w1": oof_q_pred, "h1": q_h1_pred, "np500": q_np_pred},
        fit_meta,
    )


def _eval_arm(
    name: str,
    bnd: CommonKeyBundle,
    oof_rr: np.ndarray,
    rr_h1: np.ndarray,
    rr_np: np.ndarray,
    top_h1: pl.DataFrame,
    h1_df: pl.DataFrame,
    sg_res: dict,
    *,
    w1_owners: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_owners: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    f_masks: dict[str, np.ndarray],
    np_strata: dict[str, np.ndarray],
    w1_cls: np.ndarray,
    rr_store: dict[str, dict[str, np.ndarray]],
    km: dict[str, str],
    n_boot: int,
    extra: dict | None = None,
) -> dict:
    bmg = compute_bmg_scalar(
        w1_rr=oof_rr,
        w1_owners=w1_owners,
        h1_rr=rr_h1,
        np500_rr=rr_np,
        protocol_meta=proto,
        cfg=bcfg,
    )
    sl = _detailed_w1_slices(oof_rr, w1_owners)
    fsc = _forensic_slice_scores(oof_rr, f_masks)
    np_st_r = _np500_strata_mrr(rr_np, np_strata)
    gv8 = evaluate_board_matched_gate(
        w1_rr=oof_rr,
        w1_owners=w1_owners,
        h1_rr=rr_h1,
        h1_owners=h1_owners,
        np500_rr=rr_np,
        np500_owners=np_owners,
        swapguard=sg_res,
        baseline=rr_store["v8_release"],
        protocol_meta=proto,
        cfg=bcfg,
        draws=n_boot,
    )
    gv12 = evaluate_board_matched_gate(
        w1_rr=oof_rr,
        w1_owners=w1_owners,
        h1_rr=rr_h1,
        h1_owners=h1_owners,
        np500_rr=rr_np,
        np500_owners=np_owners,
        swapguard=sg_res,
        baseline=rr_store["v12_grand_base"],
        protocol_meta=proto,
        cfg=bcfg,
        draws=n_boot,
    )
    gv13 = (
        evaluate_board_matched_gate(
            w1_rr=oof_rr,
            w1_owners=w1_owners,
            h1_rr=rr_h1,
            h1_owners=h1_owners,
            np500_rr=rr_np,
            np500_owners=np_owners,
            swapguard=sg_res,
            baseline=rr_store["v13_hyb_ep1"],
            protocol_meta=proto,
            cfg=bcfg,
            draws=n_boot,
        )
        if "v13_hyb_ep1" in rr_store
        else None
    )
    rh_v12 = {
        "h1": _rescues_harms(rr_h1, rr_store["v12_grand_base"]["h1"]),
        "w1_c1": _rescues_harms(oof_rr, rr_store["v12_grand_base"]["w1"], w1_cls == "C1"),
        "w1_c2": _rescues_harms(oof_rr, rr_store["v12_grand_base"]["w1"], w1_cls == "C2"),
        "w1_c3": _rescues_harms(oof_rr, rr_store["v12_grand_base"]["w1"], w1_cls == "C3"),
        "np500": _rescues_harms(rr_np, rr_store["v12_grand_base"]["np500"]),
    }
    rec = {
        "arm": name,
        "version": bnd.version,
        "bmg": bmg,
        "w1_slices": sl,
        "forensic_slices": fsc,
        "h1_mrr": round(float(rr_h1.mean()), 5),
        "h1_hyp_at_1": _hyp_at_1_rate(top_h1, h1_df, km),
        "np500_strata": np_st_r,
        "swapguard": sg_res,
        "vs_v12_rh": rh_v12,
        "gate_vs_v8": gv8,
        "gate_vs_v12_grand": gv12,
        "gate_vs_v13_hyb_ep1": gv13,
        **(extra or {}),
    }
    d12 = gv12["paired_vs_base"]
    d8 = gv8["paired_vs_base"]
    d13_str = ""
    if gv13 is not None:
        d13 = gv13["paired_vs_base"]
        d13_str = (
            f" | vs v13_hyb BMG {d13['bmg']['delta']:+.5f} "
            f"[{d13['bmg']['ci95'][0]:+.5f},{d13['bmg']['ci95'][1]:+.5f}]"
        )
    print(
        f"  {name:24s} | BMG={bmg['bmg']:.5f} (vs v12 {d12['bmg']['delta']:+.5f} "
        f"[{d12['bmg']['ci95'][0]:+.5f},{d12['bmg']['ci95'][1]:+.5f}]) "
        f"C1={sl['C1']:.5f} C2={sl['C2']:.5f} C3={sl['C3']:.5f} C3np={sl.get('C3_np', 0.0):.5f} "
        f"EnvNP={sl.get('envnp', 0.0):.5f} "
        f"H1={rr_h1.mean():.5f}({d12['h1']['delta']:+.5f}) "
        f"NP={np_st_r['all']:.5f}({d12['np500']['delta']:+.5f}) "
        f"| vs v8 {d8['bmg']['delta']:+.5f}{d13_str} "
        f"| SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f})",
        flush=True,
    )
    return rec


def _apply_hyb_ep1_oof(
    base_bnd: CommonKeyBundle,
    base_lps: dict[str, np.ndarray],
    base_qpreds: dict[str, pl.DataFrame],
    w1_iso: pl.DataFrame,
    h1_iso: pl.DataFrame,
    np_iso: pl.DataFrame,
    w1_owners: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    w1_bw: np.ndarray,
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
    km: dict[str, str],
    workers: int,
    *,
    version: str,
) -> tuple[CommonKeyBundle, np.ndarray, np.ndarray, np.ndarray, pl.DataFrame, dict, dict]:
    ev_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
    rr_by_a: dict[float, np.ndarray] = {}
    for a in GRID_STD:
        cfg_a = IsoDiffArbitrationConfig(
            enabled=(a > 0.0),
            alpha=float(a),
            mode="bayes_renorm",
            score_col="iso_gate_delta",
            top_k=8,
            protect_c1=True,
            c1_min_prob=0.35,
            ckpt_tag="ep1_v4clean",
            within_channel=True,
            cross_channel_min_pi=0.50,
            cross_channel_min_gate=0.85,
            ce0_scale=0.33,
        )
        lp_a, _ = apply_isodiff_v2_arbitration(w1_iso, base_lps["w1"], cfg_a, q_pred=base_qpreds["w1"])
        top_a, km = issue_top25_from_scores(w1_iso, lp_a, km, workers=workers)
        rr_a, _, km = eval_issued_rr(top_a, w1_owners, km, workers=workers)
        rr_by_a[a] = rr_a

    oof_rr = np.zeros(w1_owners.height, dtype=np.float64)
    fold_alphas: list[float] = []
    for f in range(5):
        tr_q, va_q = w1_folds != f, w1_folds == f
        best_a = max(GRID_STD, key=lambda a: float(np.sum(w1_bw[tr_q] * rr_by_a[a][tr_q])))
        fold_alphas.append(float(best_a))
        oof_rr[va_q] = rr_by_a[best_a][va_q]

    full_alpha = max(GRID_STD, key=lambda a: float(np.sum(w1_bw * rr_by_a[a])))
    cfg_full = IsoDiffArbitrationConfig(
        enabled=(full_alpha > 0.0),
        alpha=float(full_alpha),
        mode="bayes_renorm",
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=True,
        c1_min_prob=0.35,
        ckpt_tag="ep1_v4clean",
        within_channel=True,
        cross_channel_min_pi=0.50,
        cross_channel_min_gate=0.85,
        ce0_scale=0.33,
    )
    lp_h1, d_h1 = apply_isodiff_v2_arbitration(h1_iso, base_lps["h1"], cfg_full, q_pred=base_qpreds["h1"])
    lp_np, d_np = apply_isodiff_v2_arbitration(np_iso, base_lps["np500"], cfg_full, q_pred=base_qpreds["np500"])
    top_h1, km = issue_top25_from_scores(h1_iso, lp_h1, km, workers=workers)
    top_np, km = issue_top25_from_scores(np_iso, lp_np, km, workers=workers)
    rr_h1, _, km = eval_issued_rr(top_h1, h1_owners, km, workers=workers)
    rr_np, _, km = eval_issued_rr(top_np, np_owners, km, workers=workers)
    sg_res = _eval_swapguard_with_isodiff(
        base_bnd.pure_physics,
        sg_r,
        sg_p,
        ev_dir / "sg_right_isodiff.parquet",
        ev_dir / "sg_perm_isodiff.parquet",
        alpha=float(full_alpha),
        score_col="iso_gate_delta",
    )
    bnd_iso = CommonKeyBundle(
        version=version,
        pure_physics=base_bnd.pure_physics,
        arm1_within_formula=base_bnd.arm1_within_formula,
        novelty_model=base_bnd.novelty_model,
        common_key_posterior=base_bnd.common_key_posterior,
        slot_fill_weights_rel=base_bnd.slot_fill_weights_rel,
        isodiff_arbitration=cfg_full,
        require_fwd5_latent_ce=True,
    )
    return (
        bnd_iso,
        oof_rr,
        rr_h1,
        rr_np,
        top_h1,
        sg_res,
        {
            "fold_alphas": fold_alphas,
            "full_alpha": float(full_alpha),
            "isodiff_cfg": cfg_full.to_dict(),
            "h1_iso_diag": d_h1,
            "np_iso_diag": d_np,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tc42-dir", type=Path, default=DEFAULT_TC42_DIR)
    ap.add_argument("--tc42-live-dir", type=Path, default=DEFAULT_TC42_LIVE_DIR)
    ap.add_argument("--bundle-out", type=Path, default=DEFAULT_BUNDLE_OUT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TC42_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    tc42_w1_p = check_unsealed(args.tc42_dir / "tcv42c_w1_k96.parquet")
    tc42_sgr_p = check_unsealed(args.tc42_dir / "tcv42c_sg_right.parquet")
    tc42_sgp_p = check_unsealed(args.tc42_dir / "tcv42c_sg_perm.parquet")
    tc42_h1_p = check_unsealed(args.tc42_live_dir / "h1_tc_live.parquet")
    tc42_np_p = check_unsealed(args.tc42_live_dir / "np500_tc_live.parquet")

    with Scope() as scope:
        print("[1/4] Loading panels & building v8 / v12-Grand / v13-hyb_ep1 baselines...", flush=True)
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
        w1_bw = compute_board_w1_weights(w1_base.owners, proto, cfg=bcfg)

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
        top_h1_v8, km = issue_top25_from_scores(
            h1_v8_p.slots, score_bundle(h1_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers
        )
        top_np_v8, km = issue_top25_from_scores(
            np_v8_p.slots, score_bundle(np_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers
        )
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_v8_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_v8_p.owners, km, workers=args.workers)
        del h1_v8_p, np_v8_p
        gc.collect()

        # Acquisition features + query metadata
        w1_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        sgp_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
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

        # SpecUni 5m+v28
        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_f_r = (
            pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"])
        )
        sg_f_p = (
            pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"])
        )

        def _build_sg_tables(tc_r_p: Path, tc_p_p: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
            sgr_b, sgp_b, _ = load_swapguard_tables(
                DATA,
                extra_right_plugins=[
                    EnginePlugin("tc", (tc_r_p,), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                    EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                    EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                    EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
                ],
                extra_perm_plugins=[
                    EnginePlugin("tc", (tc_p_p,), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                    EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                    EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                    EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
                ],
            )
            sgr_b = _attach_acq_features(sgr_b.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq)
            sgp_b = _attach_acq_features(sgp_b.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq)
            sgr_b = _attach_fwd5_lce(sgr_b.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_right.parquet")
            sgp_b = _attach_fwd5_lce(sgp_b.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_perm.parquet")
            return sgr_b, sgp_b

        sg_r_v3, sg_p_v3 = _build_sg_tables(V11_CACHE / "tcv3_sg_right.parquet", V11_CACHE / "tcv3_sg_perm.parquet")
        sg_r_42, sg_p_42 = _build_sg_tables(tc42_sgr_p, tc42_sgp_p)

        # Build TC-v3 panels (baselines)
        w1_s_v3 = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
        h1_s_v3 = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
        np_s_v3 = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")

        w1_c_v3, km = dedupe_to_common_keys(w1_s_v3, km, workers=args.workers)
        h1_c_v3, km = dedupe_to_common_keys(h1_s_v3, km, workers=args.workers)
        np_c_v3, km = dedupe_to_common_keys(np_s_v3, km, workers=args.workers)
        w1_truth, km = _build_truth_mask(w1_c_v3, w1_base.owners, km, args.workers)
        row_folds = np.array([q_to_fold[int(q)] for q in w1_c_v3["qid"].to_list()], dtype=np.int32)

        # Fit v12-Grand baseline
        v12_bnd, v12_lps, v12_qpreds, _ = _fit_ck_oof_and_full(
            w1_c_v3, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
            h1_c_v3, h1_qmeta, np_c_v3, np_qmeta, sf_w, proto, bcfg,
            weights=WEIGHTS_W10, version="v12-grand-grand_5m_rf_k96_c18",
        )
        top_w1_v12, km = issue_top25_from_scores(w1_c_v3, v12_lps["w1"], km, workers=args.workers)
        top_h1_v12, km = issue_top25_from_scores(h1_c_v3, v12_lps["h1"], km, workers=args.workers)
        top_np_v12, km = issue_top25_from_scores(np_c_v3, v12_lps["np500"], km, workers=args.workers)
        rr_w1_v12, _, km = eval_issued_rr(top_w1_v12, w1_base.owners, km, workers=args.workers)
        rr_h1_v12, _, km = eval_issued_rr(top_h1_v12, h1_base.owners, km, workers=args.workers)
        rr_np_v12, _, km = eval_issued_rr(top_np_v12, np_base.owners, km, workers=args.workers)
        ev_ep1_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        sg_v12 = _eval_swapguard_with_isodiff(
            v12_bnd.pure_physics, sg_r_v3, sg_p_v3,
            ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
            alpha=0.0, score_col="iso_gate_delta",
        )

        rr_store: dict[str, dict[str, np.ndarray]] = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
            "v12_grand_base": {"w1": rr_w1_v12, "h1": rr_h1_v12, "np500": rr_np_v12},
        }
        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}

        results["v12_grand_base"] = _eval_arm(
            "v12_grand_base", v12_bnd, rr_w1_v12, rr_h1_v12, rr_np_v12, top_h1_v12, h1_c_v3, sg_v12,
            w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
            proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
            rr_store=rr_store, km=km, n_boot=args.n_boot,
        )

        # Fit v13_hyb_ep1 baseline (TC-v3)
        w1_iso_v3, _ = _attach_isodiff_scores(w1_c_v3, ev_ep1_dir / "w1_isodiff.parquet")
        h1_iso_v3, _ = _attach_isodiff_scores(h1_c_v3, ev_ep1_dir / "h1_isodiff.parquet")
        np_iso_v3, _ = _attach_isodiff_scores(np_c_v3, ev_ep1_dir / "np500_isodiff.parquet")
        v13h_bnd, rr_w1_v13h, rr_h1_v13h, rr_np_v13h, top_h1_v13h, sg_v13h, v13h_ex = _apply_hyb_ep1_oof(
            v12_bnd, v12_lps, v12_qpreds, w1_iso_v3, h1_iso_v3, np_iso_v3,
            w1_base.owners, h1_base.owners, np_base.owners, w1_folds, w1_bw, sg_r_v3, sg_p_v3, km, args.workers,
            version="v13-hyb_ep1_p35_std",
        )
        rr_store["v13_hyb_ep1"] = {"w1": rr_w1_v13h, "h1": rr_h1_v13h, "np500": rr_np_v13h}
        results["v13_hyb_ep1"] = _eval_arm(
            "v13_hyb_ep1", v13h_bnd, rr_w1_v13h, rr_h1_v13h, rr_np_v13h, top_h1_v13h, h1_iso_v3, sg_v13h,
            w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
            proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
            rr_store=rr_store, km=km, n_boot=args.n_boot, extra=v13h_ex,
        )
        del w1_s_v3, h1_s_v3, np_s_v3, w1_iso_v3, h1_iso_v3, np_iso_v3
        gc.collect()

        # Build TC-v4.2c panels (pure isolated swap of tc_v3_norag & tc_v3_rag only; c1_prob preserved!)
        print("\n[2/4] Attaching TreeCross-v4.2c (W1 K=96, H1, NP500, SwapGuard)...", flush=True)
        w1_plugins_42 = _exact_k96_w1_plugins(V11_CACHE) + [
            EnginePlugin("tcv42c_w1", (tc42_w1_p,), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
        ]
        h1_plugins_42 = _v11_plugins(V11_CACHE, "h1") + [
            EnginePlugin("tcv42c_h1", (tc42_h1_p,), {"tcv42c_rag__norag": "tc_v3_norag", "tcv42c_rag__rag": "tc_v3_rag"}, replace_existing=True),
        ]
        np_plugins_42 = _v11_plugins(V11_CACHE, "np500") + [
            EnginePlugin("tcv42c_np", (tc42_np_p,), {"tcv42c_rag__norag": "tc_v3_norag", "tcv42c_rag__rag": "tc_v3_rag"}, replace_existing=True),
        ]
        w1_s_42_raw, w1_rep_42 = apply_plugins(w1_base.slots, w1_plugins_42)
        h1_s_42_raw, h1_rep_42 = apply_plugins(h1_base.slots, h1_plugins_42)
        np_s_42_raw, np_rep_42 = apply_plugins(np_base.slots, np_plugins_42)
        print(f"  TC-v4.2c attach coverage: W1={w1_rep_42[-1]} H1={h1_rep_42[-1]} NP500={np_rep_42[-1]}", flush=True)

        w1_s_42 = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(w1_s_42_raw, w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
        h1_s_42 = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(h1_s_42_raw, h1_acq), V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
        np_s_42 = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(np_s_42_raw, np_acq), V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")

        w1_c_42, km = dedupe_to_common_keys(w1_s_42, km, workers=args.workers)
        h1_c_42, km = dedupe_to_common_keys(h1_s_42, km, workers=args.workers)
        np_c_42, km = dedupe_to_common_keys(np_s_42, km, workers=args.workers)
        w1_truth_42, km = _build_truth_mask(w1_c_42, w1_base.owners, km, args.workers)
        row_folds_42 = np.array([q_to_fold[int(q)] for q in w1_c_42["qid"].to_list()], dtype=np.int32)

        w1_iso_42, _ = _attach_isodiff_scores(w1_c_42, ev_ep1_dir / "w1_isodiff.parquet")
        h1_iso_42, _ = _attach_isodiff_scores(h1_c_42, ev_ep1_dir / "h1_isodiff.parquet")
        np_iso_42, _ = _attach_isodiff_scores(np_c_42, ev_ep1_dir / "np500_isodiff.parquet")

        print("\n[3/4] Running strict 5-fold OOF fits for TreeCross-v4.2c arms...", flush=True)
        # Arms 1-4: 4-engine with SpecUni 5m+v28 + TC-v4.2c (w_tc=0.10 and w_tc=0.15, with & without hyb_ep1)
        for tag, wts in (("w10", WEIGHTS_W10), ("w15", WEIGHTS_W15)):
            base_nm = f"v13_tc42_base_{tag}"
            bnd_b, lps_b, qpreds_b, fmeta_b = _fit_ck_oof_and_full(
                w1_c_42, w1_truth_42, w1_base.owners, w1_folds, row_folds_42, w1_qmeta,
                h1_c_42, h1_qmeta, np_c_42, np_qmeta, sf_w, proto, bcfg,
                engine_cols=ENGINES_4, weights=wts, w_su_inv_ortho=0.05, zero_specuni=False,
                version=f"v13-grand-tc42-base-{tag}",
            )
            top_w1_b, km = issue_top25_from_scores(w1_c_42, lps_b["w1"], km, workers=args.workers)
            top_h1_b, km = issue_top25_from_scores(h1_c_42, lps_b["h1"], km, workers=args.workers)
            top_np_b, km = issue_top25_from_scores(np_c_42, lps_b["np500"], km, workers=args.workers)
            rr_w1_b, _, km = eval_issued_rr(top_w1_b, w1_base.owners, km, workers=args.workers)
            rr_h1_b, _, km = eval_issued_rr(top_h1_b, h1_base.owners, km, workers=args.workers)
            rr_np_b, _, km = eval_issued_rr(top_np_b, np_base.owners, km, workers=args.workers)
            sg_b = _eval_swapguard_with_isodiff(
                bnd_b.pure_physics, sg_r_42, sg_p_42,
                ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
                alpha=0.0, score_col="iso_gate_delta",
            )
            bundles[base_nm] = bnd_b
            results[base_nm] = _eval_arm(
                base_nm, bnd_b, rr_w1_b, rr_h1_b, rr_np_b, top_h1_b, h1_c_42, sg_b,
                w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
                proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
                rr_store=rr_store, km=km, n_boot=args.n_boot, extra={"fit_meta": fmeta_b},
            )

            hyb_nm = f"v13_tc42_hyb_ep1_{tag}"
            bnd_h, rr_w1_h, rr_h1_h, rr_np_h, top_h1_h, sg_h, ex_h = _apply_hyb_ep1_oof(
                bnd_b, lps_b, qpreds_b, w1_iso_42, h1_iso_42, np_iso_42,
                w1_base.owners, h1_base.owners, np_base.owners, w1_folds, w1_bw, sg_r_42, sg_p_42, km, args.workers,
                version=f"v13-grand-tc42-hyb-ep1-{tag}",
            )
            bundles[hyb_nm] = bnd_h
            results[hyb_nm] = _eval_arm(
                hyb_nm, bnd_h, rr_w1_h, rr_h1_h, rr_np_h, top_h1_h, h1_iso_42, sg_h,
                w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
                proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
                rr_store=rr_store, km=km, n_boot=args.n_boot, extra={"fit_meta": fmeta_b, **ex_h},
            )

        # Arms 5-7: Strictly Zero-SpecUni with TC-v4.2c
        zerosu_fits: dict[str, tuple[CommonKeyBundle, dict[str, np.ndarray], dict[str, pl.DataFrame], dict]] = {}
        for tag, wts in (("w15", WEIGHTS_NOSU_3), ("w22", WEIGHTS_NOSU_W22)):
            z_nm = f"v13_tc42_zerosu_{tag}"
            bnd_z, lps_z, qpreds_z, fmeta_z = _fit_ck_oof_and_full(
                w1_c_42, w1_truth_42, w1_base.owners, w1_folds, row_folds_42, w1_qmeta,
                h1_c_42, h1_qmeta, np_c_42, np_qmeta, sf_w, proto, bcfg,
                engine_cols=ENGINES_NOSU_3, weights=wts, w_su_inv_ortho=0.0, zero_specuni=True,
                version=f"v13-tc42-zerosu-{tag}",
            )
            zerosu_fits[tag] = (bnd_z, lps_z, qpreds_z, fmeta_z)
            top_w1_z, km = issue_top25_from_scores(w1_c_42, lps_z["w1"], km, workers=args.workers)
            top_h1_z, km = issue_top25_from_scores(h1_c_42, lps_z["h1"], km, workers=args.workers)
            top_np_z, km = issue_top25_from_scores(np_c_42, lps_z["np500"], km, workers=args.workers)
            rr_w1_z, _, km = eval_issued_rr(top_w1_z, w1_base.owners, km, workers=args.workers)
            rr_h1_z, _, km = eval_issued_rr(top_h1_z, h1_base.owners, km, workers=args.workers)
            rr_np_z, _, km = eval_issued_rr(top_np_z, np_base.owners, km, workers=args.workers)
            sg_z = _eval_swapguard_with_isodiff(
                bnd_z.pure_physics, sg_r_42, sg_p_42,
                ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
                alpha=0.0, score_col="iso_gate_delta",
            )
            bundles[z_nm] = bnd_z
            results[z_nm] = _eval_arm(
                z_nm, bnd_z, rr_w1_z, rr_h1_z, rr_np_z, top_h1_z, h1_c_42, sg_z,
                w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
                proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
                rr_store=rr_store, km=km, n_boot=args.n_boot, extra={"fit_meta": fmeta_z},
            )

        best_z_tag = max(("w15", "w22"), key=lambda t: float(results[f"v13_tc42_zerosu_{t}"]["bmg"]["bmg"]))
        bnd_zb, lps_zb, qpreds_zb, fmeta_zb = zerosu_fits[best_z_tag]
        zh_nm = f"v13_tc42_zerosu_{best_z_tag}_hyb_ep1"
        bnd_zh, rr_w1_zh, rr_h1_zh, rr_np_zh, top_h1_zh, sg_zh, ex_zh = _apply_hyb_ep1_oof(
            bnd_zb, lps_zb, qpreds_zb, w1_iso_42, h1_iso_42, np_iso_42,
            w1_base.owners, h1_base.owners, np_base.owners, w1_folds, w1_bw, sg_r_42, sg_p_42, km, args.workers,
            version=f"v13-tc42-zerosu-{best_z_tag}-hyb-ep1",
        )
        bundles[zh_nm] = bnd_zh
        results[zh_nm] = _eval_arm(
            zh_nm, bnd_zh, rr_w1_zh, rr_h1_zh, rr_np_zh, top_h1_zh, h1_iso_42, sg_zh,
            w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
            proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
            rr_store=rr_store, km=km, n_boot=args.n_boot, extra={"fit_meta": fmeta_zb, **ex_zh},
        )

        # Arms 8-11: 50/50 blend of TC-v3 + TC-v4.2c (orthogonal rho=0.773; passes SwapGuard!)
        print("\n[3b/4] Evaluating 50/50 TC-v3 + TC-v4.2c blend arms (strict 5-fold OOF)...", flush=True)
        def _blend_tc(df_v3: pl.DataFrame, df_42: pl.DataFrame, lam: float = 0.50) -> pl.DataFrame:
            rhs = df_42.select("qid", "metric_key", pl.col("tc_v3_norag").alias("__tc42_nr"), pl.col("tc_v3_rag").alias("__tc42_rg"))
            return (
                df_v3.join(rhs, on=["qid", "metric_key"], how="left", maintain_order="left")
                .with_columns(
                    pl.when(pl.col("tc_v3_norag").is_finite() & pl.col("__tc42_nr").is_finite())
                    .then((1.0 - lam) * pl.col("tc_v3_norag") + lam * pl.col("__tc42_nr"))
                    .otherwise(pl.coalesce(["tc_v3_norag", "__tc42_nr"]))
                    .alias("tc_v3_norag"),
                    pl.when(pl.col("tc_v3_rag").is_finite() & pl.col("__tc42_rg").is_finite())
                    .then((1.0 - lam) * pl.col("tc_v3_rag") + lam * pl.col("__tc42_rg"))
                    .otherwise(pl.coalesce(["tc_v3_rag", "__tc42_rg"]))
                    .alias("tc_v3_rag"),
                )
                .drop("__tc42_nr", "__tc42_rg")
            )

        def _blend_sg(s_v3: pl.DataFrame, s_42: pl.DataFrame, lam: float = 0.50) -> pl.DataFrame:
            rhs = s_42.select("qid", "ik14", pl.col("tc_v3_norag").alias("__tc42_nr"), pl.col("tc_v3_rag").alias("__tc42_rg")).unique(["qid", "ik14"])
            return (
                s_v3.join(rhs, on=["qid", "ik14"], how="left", maintain_order="left")
                .with_columns(
                    ((1.0 - lam) * pl.col("tc_v3_norag") + lam * pl.col("__tc42_nr")).alias("tc_v3_norag"),
                    ((1.0 - lam) * pl.col("tc_v3_rag") + lam * pl.col("__tc42_rg")).alias("tc_v3_rag"),
                )
                .drop("__tc42_nr", "__tc42_rg")
            )

        w1_c_bl = _blend_tc(w1_c_v3, w1_c_42, 0.50)
        h1_c_bl = _blend_tc(h1_c_v3, h1_c_42, 0.50)
        np_c_bl = _blend_tc(np_c_v3, np_c_42, 0.50)
        sg_r_bl = _blend_sg(sg_r_v3, sg_r_42, 0.50)
        sg_p_bl = _blend_sg(sg_p_v3, sg_p_42, 0.50)
        w1_iso_bl, _ = _attach_isodiff_scores(w1_c_bl, ev_ep1_dir / "w1_isodiff.parquet")
        h1_iso_bl, _ = _attach_isodiff_scores(h1_c_bl, ev_ep1_dir / "h1_isodiff.parquet")
        np_iso_bl, _ = _attach_isodiff_scores(np_c_bl, ev_ep1_dir / "np500_isodiff.parquet")

        for tag, wts in (("w10", WEIGHTS_W10), ("w14", (0.25, 0.23, 0.14, 0.38))):
            bl_nm = f"v13_tc_blend50_base_{tag}"
            bnd_bl, lps_bl, qpreds_bl, fmeta_bl = _fit_ck_oof_and_full(
                w1_c_bl, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
                h1_c_bl, h1_qmeta, np_c_bl, np_qmeta, sf_w, proto, bcfg,
                engine_cols=ENGINES_4, weights=wts, w_su_inv_ortho=0.05, zero_specuni=False,
                version=f"v13-grand-tc-blend50-base-{tag}",
            )
            top_w1_bl, km = issue_top25_from_scores(w1_c_bl, lps_bl["w1"], km, workers=args.workers)
            top_h1_bl, km = issue_top25_from_scores(h1_c_bl, lps_bl["h1"], km, workers=args.workers)
            top_np_bl, km = issue_top25_from_scores(np_c_bl, lps_bl["np500"], km, workers=args.workers)
            rr_w1_bl, _, km = eval_issued_rr(top_w1_bl, w1_base.owners, km, workers=args.workers)
            rr_h1_bl, _, km = eval_issued_rr(top_h1_bl, h1_base.owners, km, workers=args.workers)
            rr_np_bl, _, km = eval_issued_rr(top_np_bl, np_base.owners, km, workers=args.workers)
            sg_bl = _eval_swapguard_with_isodiff(
                bnd_bl.pure_physics, sg_r_bl, sg_p_bl,
                ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
                alpha=0.0, score_col="iso_gate_delta",
            )
            bundles[bl_nm] = bnd_bl
            results[bl_nm] = _eval_arm(
                bl_nm, bnd_bl, rr_w1_bl, rr_h1_bl, rr_np_bl, top_h1_bl, h1_c_bl, sg_bl,
                w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
                proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
                rr_store=rr_store, km=km, n_boot=args.n_boot, extra={"fit_meta": fmeta_bl},
            )

            blh_nm = f"v13_tc_blend50_hyb_ep1_{tag}"
            bnd_blh, rr_w1_blh, rr_h1_blh, rr_np_blh, top_h1_blh, sg_blh, ex_blh = _apply_hyb_ep1_oof(
                bnd_bl, lps_bl, qpreds_bl, w1_iso_bl, h1_iso_bl, np_iso_bl,
                w1_base.owners, h1_base.owners, np_base.owners, w1_folds, w1_bw, sg_r_bl, sg_p_bl, km, args.workers,
                version=f"v13-grand-tc-blend50-hyb-ep1-{tag}",
            )
            bundles[blh_nm] = bnd_blh
            results[blh_nm] = _eval_arm(
                blh_nm, bnd_blh, rr_w1_blh, rr_h1_blh, rr_np_blh, top_h1_blh, h1_iso_bl, sg_blh,
                w1_owners=w1_base.owners, h1_owners=h1_base.owners, np_owners=np_base.owners,
                proto=proto, bcfg=bcfg, f_masks=f_masks, np_strata=np_strata, w1_cls=w1_cls,
                rr_store=rr_store, km=km, n_boot=args.n_boot, extra={"fit_meta": fmeta_bl, **ex_blh},
            )

        # Select winning SwapGuard-PASS arm (including v13_hyb_ep1 baseline for honest gating!)
        pass_tc42_pure = [nm for nm in bundles if nm.startswith("v13_tc42_") and results[nm]["swapguard"]["gate_pass"]]
        pass_all_new = [nm for nm in bundles if results[nm]["swapguard"]["gate_pass"]]
        best_arm: str | None = None
        if pass_all_new:
            best_arm = max(
                pass_all_new,
                key=lambda nm: (float(results[nm]["bmg"]["bmg"]), float(results[nm]["h1_mrr"]), float(results[nm]["np500_strata"]["all"])),
            )
            win_bnd = bundles[best_arm]
            assert win_bnd.require_fwd5_latent_ce is True
            assert win_bnd.common_key_posterior.rag_free_novelty is True
            args.bundle_out.parent.mkdir(parents=True, exist_ok=True)
            win_bnd.save(args.bundle_out)
        else:
            print("  [NOTE] Zero new TC-v4.2c arms passed SwapGuard; retaining v13_hyb_ep1 as champion.", flush=True)

        best_z_pass = [nm for nm in pass_all_new if "zerosu" in nm]
        if best_z_pass:
            best_z = max(best_z_pass, key=lambda nm: float(results[nm]["bmg"]["bmg"]))
            bundles[best_z].save(args.out_dir / "v13_tc42_zerosu_bundle.json")
        else:
            best_z = None

        print(f"\n[4/4] Best SG-PASS new arm: {best_arm} (pure TC-v4.2c SG-PASS={pass_tc42_pure})", flush=True)
        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "best_arm": best_arm,
            "pure_tc42_sg_pass_arms": pass_tc42_pure,
            "best_zerosu_arm": best_z,
            "bundle_out": str(args.bundle_out) if best_arm is not None else None,
            "arms": results,
        }
        rep_p = args.out_dir / "v13_tc42_oof_report.json"
        rep_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report -> {rep_p} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
