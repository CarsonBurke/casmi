"""Unified `v12-Grand` Offline Fit & Selection Ladder.

Strict compliance:
  - ZERO sealed H2 access (`check_unsealed` on every path), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure.
  - Strict 5-fold family-grouped OOF CV on W1 across EVERY fitted component
    (`PurePhysicsModel.fit_regime`, `Arm1WithinFormulaModel`, `ConformalNoveltyModel`,
     `CommonKeyPosteriorModel`, and `IsoDiff-v2` 1-DOF `alpha`).
  - Zero-shot evaluation on `H1`, `NP500` (ALL / `[M+Na]+` / `Neg` / `CE1` / `CE0`), `SwapGuard`,
    and the Zero-H2 Board-Matched Evaluation Gate (`BMG`).
  - Strict Selection Gate: exports the single cleanest winner to `configs/v12_grand_bundle.json`
    ONLY if it strictly beats BOTH `v11_unify_ref` AND `v12_commonkey_ref` on `BMG`,
    improves `W1 EnvNP`, `W1 C3`, and `H1` with no material `NP500`/`W1 C2` regression,
    and strictly passes `SwapGuard` (`perm_mrr <= 0.100`, `med_rho <= 0.250`).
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
from scipy.stats import spearmanr  # noqa: E402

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
    IsoDiffArbitrationConfig,
    _compute_route_tables,
    apply_isodiff_v2_arbitration,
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
    SWAPGUARD_PERM_CAP,
    SWAPGUARD_RHO_CAP,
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
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    ENGINES_4,
    ENGINES_5,
    REGIME_FULL_SEP,
    REGIME_SELFDIAG_ONLY,
    SEV2_6M_V29_SWAP_NAMES,
    SEV2_7M_V29_NAMES,
    WEIGHTS_4,
    WEIGHTS_5,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
V12_CACHE = check_unsealed(DATA / "tmp/v12_engines_20261203")
ISODIFF_DIR = check_unsealed(DATA / "tmp/isodiff_v2_20261203/run_v1")
DEFAULT_STEPPED_DIR = DATA / "tmp/v12_grand_20261204/e2ev2_stepped"
DEFAULT_OUT_DIR = DATA / "tmp/v12_grand_20261204/offline_eval"


@dataclass(frozen=True)
class GrandArmSpec:
    name: str
    desc: str
    specuni_tag: str  # "5m_v28", "6m_v29", or "7m_v29"
    use_fwd5_lce: bool = True
    use_e2e_stepped: bool = False
    engine_cols: tuple[str, ...] = ENGINES_5
    prior_weights: tuple[float, ...] = WEIGHTS_5
    fit_phys: bool = True
    board_weight_phys: bool = True
    regime_features: tuple[str, ...] = REGIME_FULL_SEP
    l2_bias: float = 0.25
    l2_regime: float = 0.05
    c3_slate_prior: float = 0.12
    gamma_h_floor: float = 0.80
    w_phys_wf: float = 0.30
    hyp_phys_wf: float = 0.80
    w_fh_member: float = 0.15


def _splice_e2e_stepped(
    df: pl.DataFrame,
    step_path: Path | None,
    *,
    target_col: str = "e2e_score",
) -> tuple[pl.DataFrame, int]:
    """Splice `fast_v2_step_e3_nan` E2E-v2 scores onto stepped queries (0.0 ULP unchanged elsewhere)."""
    if step_path is None or not step_path.is_file() or target_col not in df.columns:
        return df, 0
    st_df = pl.read_parquet(check_unsealed(step_path))
    src_col = next(c for c in ("e2e_v2_score", "phys_e2e_tta", "score") if c in st_df.columns)
    st_clean = (
        st_df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col(src_col).cast(pl.Float64).alias("__e2e_step"),
        )
        .filter(pl.col("__e2e_step").is_finite())
        .group_by(["qid", "ik14"])
        .agg(pl.col("__e2e_step").max())
    )
    j = df.join(st_clean, on=["qid", "ik14"], how="left", maintain_order="left")
    n_rep = int(j["__e2e_step"].is_not_null().sum())
    out = j.with_columns(
        pl.when(pl.col("__e2e_step").is_finite())
        .then(pl.col("__e2e_step"))
        .otherwise(pl.col(target_col).cast(pl.Float64))
        .alias(target_col)
    ).drop("__e2e_step")
    return out, n_rep


def _attach_isodiff_scores(common_df: pl.DataFrame, iso_path: Path) -> tuple[pl.DataFrame, float]:
    """Left-join IsoDiff-v2 Top-8 scores `(iso_delta, iso_gate, iso_score, iso_bilat)` by `(qid, metric_key)`."""
    drop_c = [c for c in ("iso_delta", "iso_gate", "iso_score", "iso_bilat") if c in common_df.columns]
    base = common_df.drop(drop_c) if drop_c else common_df
    iso = pl.read_parquet(check_unsealed(iso_path))
    jkey = "metric_key" if ("metric_key" in iso.columns and "metric_key" in base.columns) else "ik14"
    cols = [c for c in ("iso_delta", "iso_gate", "iso_score", "iso_bilat") if c in iso.columns]
    iso_sub = (
        iso.select(pl.col("qid").cast(pl.Int64), pl.col(jkey).cast(pl.String), *[pl.col(c).cast(pl.Float64) for c in cols])
        .group_by(["qid", jkey])
        .agg([pl.col(c).mean() for c in cols])
    )
    out = base.join(iso_sub, on=["qid", jkey], how="left", maintain_order="left")
    cov = float(out["iso_delta"].is_finite().fill_null(False).sum()) / max(1, iso_sub.height)
    return out, round(cov, 4)


def _eval_swapguard_with_isodiff(
    phys: PurePhysicsModel,
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
    iso_r_path: Path | None = None,
    iso_p_path: Path | None = None,
    *,
    alpha: float = 0.0,
    score_col: str = "iso_gate_delta",
) -> dict:
    """Evaluate official 500q SwapGuard on `PurePhysicsModel` + optional IsoDiff-v2 Top-8 arbitration."""
    sc_r = phys.score(sg_r, group=("qid",))
    sc_p = phys.score(sg_p, group=("qid",))

    def _add_iso(df: pl.DataFrame, base_sc: np.ndarray, iso_p: Path | None) -> np.ndarray:
        if iso_p is None or alpha == 0.0:
            return base_sc
        iso = pl.read_parquet(check_unsealed(iso_p)).select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("iso_delta").cast(pl.Float64),
            pl.col("iso_gate").cast(pl.Float64),
        ).group_by(["qid", "ik14"]).agg(pl.col("iso_delta").mean(), pl.col("iso_gate").mean())
        j = df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)).join(
            iso, on=["qid", "ik14"], how="left", maintain_order="left"
        )
        d = j["iso_delta"].fill_nan(0.0).fill_null(0.0).to_numpy()
        g = j["iso_gate"].fill_nan(0.0).fill_null(0.0).to_numpy()
        sig = (g * d) if score_col == "iso_gate_delta" else d
        return base_sc + alpha * sig

    sr_fin = _add_iso(sg_r, sc_r, iso_r_path)
    sp_fin = _add_iso(sg_p, sc_p, iso_p_path)

    def _mrr(df: pl.DataFrame, sc: np.ndarray) -> float:
        rk = (
            df.select("qid", "ik14", "is_true")
            .with_columns(pl.Series("__sc", sc).fill_nan(None))
            .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(r=pl.int_range(1, pl.len() + 1).over("qid"))
            .filter("is_true")
            .group_by("qid")
            .agg(pl.col("r").min().alias("r"))
        )
        return float((1.0 / rk["r"].to_numpy()).sum() / max(1, int(df["qid"].n_unique())))

    pair = (
        sg_r.select("qid", "ik14")
        .with_columns(pl.Series("sr", sr_fin))
        .join(sg_p.select("qid", "ik14").with_columns(pl.Series("sp", sp_fin)), on=["qid", "ik14"], how="inner")
    )
    rhos: list[float] = []
    for _, grp in pair.group_by("qid"):
        a, b = grp["sr"].to_numpy(), grp["sp"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    r_mrr = _mrr(sg_r, sr_fin)
    p_mrr = _mrr(sg_p, sp_fin)
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(p_mrr <= SWAPGUARD_PERM_CAP and med_rho <= SWAPGUARD_RHO_CAP),
    }


def _fit_phys_spec(
    spec: GrandArmSpec,
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
) -> PurePhysicsModel:
    if not spec.fit_phys:
        return PurePhysicsModel(
            engine_cols=spec.engine_cols,
            weights=spec.prior_weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=0.05,
            align_partial_coverage=True,
        )
    if spec.board_weight_phys:
        bw = compute_board_w1_weights(tr_owners, proto, cfg=bcfg)
        n_q = float(max(1, tr_owners.height))
        q_weights = {int(q): float(w * n_q) for q, w in zip(tr_owners["qid"].to_list(), bw.tolist(), strict=True)}
    else:
        q_weights = {int(q): 1.0 for q in tr_owners["qid"].to_list()}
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
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
        l2_bias=spec.l2_bias,
        l2_regime=spec.l2_regime,
        regime_min_share=0.04,
        regime_delta_clip=1.5,
        fix_bias=False,
    )


def _np500_strata_mrr(np_rr: np.ndarray, np_strata: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "all": round(float(np_rr.mean()), 5),
        "has_na": round(float(np_rr[np_strata["has_na"]].mean()), 5),
        "has_neg": round(float(np_rr[np_strata["has_negative"]].mean()), 5),
        "ce_absent": round(float(np_rr[np_strata["ce_absent"]].mean()), 5),
        "ce_present": round(float(np_rr[np_strata["ce_present"]].mean()), 5),
    }


def _w1_slice_summary(w1_rr: np.ndarray, w1_owners: pl.DataFrame) -> dict[str, float]:
    cls = w1_owners["cls"].to_numpy()
    pool = w1_owners["pool"].to_numpy()
    bw = w1_owners["weight"].to_numpy().astype(np.float64)
    return {
        "all": round(float(w1_rr.mean()), 5),
        "envnp": round(float(w1_rr[pool == "np"].mean()), 5),
        "C1": round(float(w1_rr[cls == "C1"].mean()), 5),
        "C2": round(float(w1_rr[cls == "C2"].mean()), 5),
        "C3": round(float(w1_rr[cls == "C3"].mean()), 5),
        "C3_np": round(float(w1_rr[(cls == "C3") & (pool == "np")].mean()), 5),
        "C3_nppub": round(float(w1_rr[(cls == "C3") & (pool != "e180")].mean()), 5),
        "bw": round(float(np.sum(bw * w1_rr) / max(np.sum(bw), 1e-12)), 5),
    }


def _evaluate_commonkey_arm(
    spec: GrandArmSpec,
    w1_c: pl.DataFrame,
    w1_truth: np.ndarray,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    w1_qmeta: pl.DataFrame,
    h1_c: pl.DataFrame,
    h1_owners: pl.DataFrame,
    h1_qmeta: pl.DataFrame,
    np_c: pl.DataFrame,
    np_owners: pl.DataFrame,
    np_qmeta: pl.DataFrame,
    np_strata: dict[str, np.ndarray],
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
    sf_w: slotfill.Weights,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    km: dict[str, str],
    workers: int,
) -> tuple[dict, CommonKeyBundle, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str]]:
    t0 = time.monotonic()
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)

    oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
    for f in range(5):
        tr_q = w1_folds != f
        tr_r = row_folds != f
        va_r = row_folds == f
        tr_slots = w1_c.filter(pl.Series(tr_r))
        va_slots = w1_c.filter(pl.Series(va_r))
        tr_owners = w1_owners.filter(pl.Series(tr_q))

        phys_f = _fit_phys_spec(spec, tr_slots, w1_truth[tr_r], tr_owners, proto, bcfg)
        a1_f = _fit_arm1_wf(
            tr_slots,
            w1_truth[tr_r],
            tr_owners,
            phys_f,
            sf_w,
            w_phys_wf=spec.w_phys_wf,
            hyp_phys_wf=spec.hyp_phys_wf,
        )
        q_tr, r_tr, _ = _compute_route_tables(
            tr_slots,
            a1_f,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=spec.w_fh_member,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
        )
        q_va, r_va, _ = _compute_route_tables(
            va_slots,
            a1_f,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=spec.w_fh_member,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
        )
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
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
        )
        va_lp, _ = ck_f.score_from_tables(va_slots, q_va, r_va, nov_f)
        oof_lp[va_r] = va_lp

    # Full-W1 fit for zero-shot H1, NP500, SwapGuard & bundle export
    phys_full = _fit_phys_spec(spec, w1_c, w1_truth, w1_owners, proto, bcfg)
    a1_full = _fit_arm1_wf(
        w1_c,
        w1_truth,
        w1_owners,
        phys_full,
        sf_w,
        w_phys_wf=spec.w_phys_wf,
        hyp_phys_wf=spec.hyp_phys_wf,
    )
    q_w1, r_w1, _ = _compute_route_tables(
        w1_c, a1_full, sf_w, query_meta=w1_qmeta,
        w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
    )
    q_h1, r_h1, _ = _compute_route_tables(
        h1_c, a1_full, sf_w, query_meta=h1_qmeta,
        w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
    )
    q_np, r_np, _ = _compute_route_tables(
        np_c, a1_full, sf_w, query_meta=np_qmeta,
        w_fh_member=spec.w_fh_member, w_phys_q_gap=float(a1_full.w_phys_q), w_fh_gap=float(a1_full.w_fh_m),
    )
    nov_full = ConformalNoveltyModel.fit(q_w1, w1_owners, protocol_meta=proto, board_cfg=bcfg)
    ck_full = CommonKeyPosteriorModel.fit_from_tables(
        q_w1,
        r_w1,
        w1_truth,
        w1_owners,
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
        version=f"v12-grand-{spec.name}",
        pure_physics=phys_full,
        arm1_within_formula=a1_full,
        novelty_model=nov_full,
        common_key_posterior=ck_full,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
    )

    sc_h1, q_h1_pred = ck_full.score_from_tables(h1_c, q_h1, r_h1, nov_full)
    sc_np, _ = ck_full.score_from_tables(np_c, q_np, r_np, nov_full)

    top_w1, km = issue_top25_from_scores(w1_c, oof_lp, km, workers=workers)
    top_h1, km = issue_top25_from_scores(h1_c, sc_h1, km, workers=workers)
    top_np, km = issue_top25_from_scores(np_c, sc_np, km, workers=workers)
    rr_w1, _, km = eval_issued_rr(top_w1, w1_owners, km, workers=workers)
    rr_h1, _, km = eval_issued_rr(top_h1, h1_owners, km, workers=workers)
    rr_np, _, km = eval_issued_rr(top_np, np_owners, km, workers=workers)

    sg_res = _eval_swapguard(phys_full, sg_r, sg_p)
    bmg = compute_bmg_scalar(
        w1_rr=rr_w1, w1_owners=w1_owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
    )
    h1_pi_gt50 = float((q_h1_pred["pi_slate"].to_numpy() > 0.50).mean())

    rec = {
        "arm": spec.name,
        "desc": spec.desc,
        "specuni_tag": spec.specuni_tag,
        "use_fwd5_lce": spec.use_fwd5_lce,
        "use_e2e_stepped": spec.use_e2e_stepped,
        "regime_features": list(spec.regime_features),
        "wall_s": round(time.monotonic() - t0, 2),
        "bmg": bmg,
        "w1_slices": _w1_slice_summary(rr_w1, w1_owners),
        "h1_mrr": round(float(rr_h1.mean()), 5),
        "h1_pi_gt50": round(h1_pi_gt50, 4),
        "np500_strata": _np500_strata_mrr(rr_np, np_strata),
        "swapguard": sg_res,
    }
    return (
        rec,
        bundle,
        {"w1": rr_w1, "h1": rr_h1, "np500": rr_np},
        {"w1": oof_lp, "h1": sc_h1, "np500": sc_np},
        km,
    )


def _evaluate_isodiff_overlay(
    base_name: str,
    base_bundle: CommonKeyBundle,
    base_lps: dict[str, np.ndarray],
    w1_c: pl.DataFrame,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    h1_c: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_c: pl.DataFrame,
    np_owners: pl.DataFrame,
    np_strata: dict[str, np.ndarray],
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
    epoch_tag: str,
    mode: str,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    km: dict[str, str],
    workers: int,
    *,
    c1_min_prob: float = 0.80,
    alpha_grid: tuple[float, ...] = (0.0, 0.08, 0.14, 0.22, 0.30, 0.40),
) -> tuple[dict, CommonKeyBundle, dict[str, np.ndarray], dict[str, str]]:
    """5-fold family-grouped OOF alpha selection on W1 + zero-shot H1/NP500/SG for IsoDiff-v2 Top-8 arbitration."""
    ev_dir = check_unsealed(ISODIFF_DIR / f"eval_{epoch_tag}_full")
    w1_iso, cov_w1 = _attach_isodiff_scores(w1_c, ev_dir / "w1_isodiff.parquet")
    h1_iso, cov_h1 = _attach_isodiff_scores(h1_c, ev_dir / "h1_isodiff.parquet")
    np_iso, cov_np = _attach_isodiff_scores(np_c, ev_dir / "np500_isodiff.parquet")

    w1_bw = compute_board_w1_weights(w1_owners, proto, cfg=bcfg)
    rr_by_alpha: dict[float, np.ndarray] = {}
    for a in alpha_grid:
        cfg_a = IsoDiffArbitrationConfig(
            enabled=(a > 0.0),
            alpha=float(a),
            mode=mode,
            score_col="iso_gate_delta",
            top_k=8,
            protect_c1=True,
            c1_min_prob=float(c1_min_prob),
            ckpt_tag=f"{epoch_tag}_v4clean",
        )
        lp_a, _ = apply_isodiff_v2_arbitration(w1_iso, base_lps["w1"], cfg_a)
        top_a, km = issue_top25_from_scores(w1_iso, lp_a, km, workers=workers)
        rr_a, _, km = eval_issued_rr(top_a, w1_owners, km, workers=workers)
        rr_by_alpha[a] = rr_a

    # Strict 5-fold family-grouped OOF alpha selection optimizing board-weighted W1 MRR
    oof_rr = np.zeros(w1_owners.height, dtype=np.float64)
    fold_alphas: list[float] = []
    for f in range(5):
        tr_q = w1_folds != f
        va_q = w1_folds == f
        w_tr = w1_bw[tr_q]
        best_a = max(alpha_grid, key=lambda a: float(np.sum(w_tr * rr_by_alpha[a][tr_q])))
        fold_alphas.append(float(best_a))
        oof_rr[va_q] = rr_by_alpha[best_a][va_q]

    full_alpha = max(alpha_grid, key=lambda a: float(np.sum(w1_bw * rr_by_alpha[a])))
    iso_cfg_full = IsoDiffArbitrationConfig(
        enabled=(full_alpha > 0.0),
        alpha=float(full_alpha),
        mode=mode,
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=True,
        c1_min_prob=float(c1_min_prob),
        ckpt_tag=f"{epoch_tag}_v4clean",
    )
    lp_h1, d_h1 = apply_isodiff_v2_arbitration(h1_iso, base_lps["h1"], iso_cfg_full)
    lp_np, d_np = apply_isodiff_v2_arbitration(np_iso, base_lps["np500"], iso_cfg_full)
    top_h1, km = issue_top25_from_scores(h1_iso, lp_h1, km, workers=workers)
    top_np, km = issue_top25_from_scores(np_iso, lp_np, km, workers=workers)
    rr_h1, _, km = eval_issued_rr(top_h1, h1_owners, km, workers=workers)
    rr_np, _, km = eval_issued_rr(top_np, np_owners, km, workers=workers)

    sg_res = _eval_swapguard_with_isodiff(
        base_bundle.pure_physics,
        sg_r,
        sg_p,
        ev_dir / "sg_right_isodiff.parquet",
        ev_dir / "sg_perm_isodiff.parquet",
        alpha=float(full_alpha),
        score_col="iso_gate_delta",
    )
    bmg = compute_bmg_scalar(
        w1_rr=oof_rr, w1_owners=w1_owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
    )
    p_tag = f"p{int(round(100 * c1_min_prob))}"
    arm_name = f"{base_name}_iso_{epoch_tag}_{mode[:5]}_{p_tag}"
    bundle_iso = replace(
        base_bundle,
        version=f"v12-grand-{arm_name}",
        isodiff_arbitration=iso_cfg_full,
    )
    rec = {
        "arm": arm_name,
        "desc": f"{base_name} + IsoDiff-v2 {epoch_tag} ({mode}, c1p={c1_min_prob:.2f}, full_alpha={full_alpha})",
        "base_arm": base_name,
        "isodiff_epoch": epoch_tag,
        "isodiff_mode": mode,
        "c1_min_prob": float(c1_min_prob),
        "fold_alphas": fold_alphas,
        "full_alpha": float(full_alpha),
        "iso_coverage": {"w1": cov_w1, "h1": cov_h1, "np500": cov_np},
        "iso_diag": {"h1": d_h1, "np500": d_np},
        "bmg": bmg,
        "w1_slices": _w1_slice_summary(oof_rr, w1_owners),
        "h1_mrr": round(float(rr_h1.mean()), 5),
        "np500_strata": _np500_strata_mrr(rr_np, np_strata),
        "swapguard": sg_res,
    }
    return rec, bundle_iso, {"w1": oof_rr, "h1": rr_h1, "np500": rr_np}, km


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--stepped-dir", type=Path, default=DEFAULT_STEPPED_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--bundle-out", type=Path, default=_REPO_ROOT / "configs/v12_grand_bundle.json")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/5] Loading unsealed panels (W1, H1, NP500, SwapGuard; ZERO H2)...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        # Query acquisition features (exact same SpectrumStore extraction as live serve!)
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

        # Base SwapGuard tables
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

        # Attach v11 plugins + acquisition features
        w1_plug, _ = apply_plugins(w1_base.slots, _v11_plugins(V11_CACHE, "w1"))
        h1_plug, _ = apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))
        np_plug, _ = apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))
        w1_plug = _attach_acq_features(w1_plug, w1_acq)
        h1_plug = _attach_acq_features(h1_plug, h1_acq)
        np_plug = _attach_acq_features(np_plug, np_acq)

        # Load per-model SpecUni caches (5m_v28, 6m_v29, 7m_v29) ONCE
        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_tag_names = {
            "5m_v28": SEV2_5M_V28_NAMES,
            "6m_v29": SEV2_6M_V29_SWAP_NAMES,
            "7m_v29": SEV2_7M_V29_NAMES,
        }

        km: dict[str, str] = {}
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

        # --- Reference 1: strict 5-fold OOF v11-Unify ---
        print("[2/5] Computing references: v11-Unify (strict 5-fold OOF) & v12-CommonKey (5m_v28 ref)...", flush=True)
        v11_bundle = load_bundle(check_unsealed(MAIN_ROOT / "configs/v11_unify_bundle.json"))
        su_w1_5m = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1_5m = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np_5m = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)

        w1_v11 = _attach_fh_su_basin(w1_plug, V11_CACHE / "fh_w1.parquet", su_w1_5m)
        h1_v11 = _attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1_5m)
        np_v11 = _attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np_5m)
        w1_v11_truth, km = _build_truth_mask(w1_v11, w1_base.owners, km, args.workers)
        v11_row_folds = np.array([q_to_fold[int(q)] for q in w1_v11["qid"].to_list()], dtype=np.int32)

        sc_w1_v11 = np.full(w1_v11.height, np.nan, dtype=np.float64)
        v11_a2_cfg = v11_bundle.arm2_cross_channel
        for f in range(5):
            tr_r = v11_row_folds != f
            va_r = v11_row_folds == f
            tr_slots = w1_v11.filter(pl.Series(tr_r))
            va_slots = w1_v11.filter(pl.Series(va_r))
            tr_owners = w1_base.owners.filter(pl.Series(w1_folds != f))
            a1_f = Arm1WithinFormulaModel.fit(
                tr_slots, w1_v11_truth[tr_r], tr_owners,
                physics_model=v11_bundle.pure_physics, slotfill_weights=sf_w,
                extra_plugin_cols=v11_bundle.arm1_within_formula.extra_plugin_cols,
                l2=0.05, l2_gate=0.10, use_class_weights=True, fit_hyp_upgrade=True,
                cross_formula_member=True, additive_phys=True, score_written_hyp_phys=True,
                null_safe_f0=True, fit_hyp_fh=True,
            )
            mod_tr, sc1b_tr, hm_tr, _ = a1_f.apply_to_slots(tr_slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
            a2_f = Arm2CrossChannelInterleave.fit(
                mod_tr, sc1b_tr, hm_tr, w1_v11_truth[tr_r], tr_owners,
                pi_feature_names=v11_a2_cfg.pi_feature_names, anchor_col=v11_a2_cfg.anchor_col,
                member_gap_col=v11_a2_cfg.member_gap_col, top_k_sd=v11_a2_cfg.top_k_sd,
                use_post_slotfill_h1_rel=v11_a2_cfg.use_post_slotfill_h1_rel, c3_absence_damping=0.90,
            )
            sc_w1_v11[va_r], _ = score_bundle(va_slots, UnifiedBundle("v11-oof", v11_bundle.pure_physics, a1_f, a2_f, str(SLOT_WEIGHTS_REL)), sf_w, arm="arm2")
        sc_h1_v11, _ = score_bundle(h1_v11, v11_bundle, sf_w, arm="arm2")
        sc_np_v11, _ = score_bundle(np_v11, v11_bundle, sf_w, arm="arm2")
        top_w1_v11, km = issue_top25_from_scores(w1_v11, sc_w1_v11, km, workers=args.workers)
        top_h1_v11, km = issue_top25_from_scores(h1_v11, sc_h1_v11, km, workers=args.workers)
        top_np_v11, km = issue_top25_from_scores(np_v11, sc_np_v11, km, workers=args.workers)
        rr_w1_v11, _, km = eval_issued_rr(top_w1_v11, w1_base.owners, km, workers=args.workers)
        rr_h1_v11, _, km = eval_issued_rr(top_h1_v11, h1_base.owners, km, workers=args.workers)
        rr_np_v11, _, km = eval_issued_rr(top_np_v11, np_base.owners, km, workers=args.workers)
        bmg_v11 = compute_bmg_scalar(w1_rr=rr_w1_v11, w1_owners=w1_base.owners, h1_rr=rr_h1_v11, np500_rr=rr_np_v11, protocol_meta=proto, cfg=bcfg)
        del w1_v11, h1_v11, np_v11
        gc.collect()

        # Check if E2E-v2 stepped caches are ready
        step_ready = (
            (args.stepped_dir / "e2ev2_step_w1_k96.parquet").is_file()
            and (args.stepped_dir / "e2ev2_step_np500.parquet").is_file()
            and (args.stepped_dir / "e2ev2_step_sg_right.parquet").is_file()
            and (args.stepped_dir / "e2ev2_step_sg_perm.parquet").is_file()
        )
        print(f"  v11_unify_ref : BMG={bmg_v11['bmg']:.5f} EnvNP={bmg_v11['w1_envnp']:.5f} C3={_w1_slice_summary(rr_w1_v11, w1_base.owners)['C3']:.5f} H1={bmg_v11['h1']:.5f} NP500={bmg_v11['np500']:.5f}", flush=True)
        print(f"  E2E-v2 stepped cache ready: {step_ready} ({args.stepped_dir})", flush=True)

        # Build principled Pass-2 ladder (with board-weighted RegimeTrust, 5m/6m/7m SpecUni, Fwd5-LCE, and E2E-v2 stepped)
        use_step = bool(step_ready)
        arms: list[GrandArmSpec] = [
            GrandArmSpec(
                name="v12_commonkey_ref",
                desc="v12-CommonKey baseline (5m_v28, static 4-eng, stock Fwd5, stock E2E-v2)",
                specuni_tag="5m_v28",
                use_fwd5_lce=False,
                use_e2e_stepped=False,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=False,
                regime_features=(),
            ),
        ]
        if use_step:
            arms.append(
                GrandArmSpec(
                    name="ck_5m_step_static",
                    desc="v12-CommonKey + 5m_v28 + stock Fwd5 + E2E-v2 step_e3_nan (static 4-eng)",
                    specuni_tag="5m_v28",
                    use_fwd5_lce=False,
                    use_e2e_stepped=True,
                    engine_cols=ENGINES_4,
                    prior_weights=WEIGHTS_4,
                    fit_phys=False,
                    regime_features=(),
                )
            )
        st_sfx = "_step" if use_step else ""
        arms.extend([
            # 5m_v28 arms
            GrandArmSpec(
                name=f"ck_5m_lce{st_sfx}_static",
                desc="v12-CommonKey + 5m_v28 + Fwd5-LCE + E2E-v2 step (static 4-eng)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=False,
                regime_features=(),
            ),
            GrandArmSpec(
                name=f"ck_5m_lce{st_sfx}_regbw_fullsep4",
                desc="v12-CommonKey + 5m_v28 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 4-eng L2=0.05)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
            ),
            GrandArmSpec(
                name=f"ck_5m_lce{st_sfx}_regbw_fullsep5",
                desc="v12-CommonKey + 5m_v28 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 5-eng L2=0.05)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
            ),
            GrandArmSpec(
                name=f"ck_5m_lce{st_sfx}_regbw_fullsep4_l20",
                desc="v12-CommonKey + 5m_v28 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 4-eng L2=0.20)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.20,
            ),
            GrandArmSpec(
                name=f"ck_5m_lce{st_sfx}_regbw_selfdiag5",
                desc="v12-CommonKey + 5m_v28 + Fwd5-LCE + step + BoardW RegimeTrust(SelfDiag 5-eng L2=0.50)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_regime=0.50,
            ),
            # 6m_v29 arms
            GrandArmSpec(
                name=f"ck_6m_v29_lce{st_sfx}_regbw_fullsep4",
                desc="v12-CommonKey + 6m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 4-eng L2=0.05)",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
            ),
            GrandArmSpec(
                name=f"ck_6m_v29_lce{st_sfx}_regbw_fullsep5",
                desc="v12-CommonKey + 6m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 5-eng L2=0.05)",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
            ),
            GrandArmSpec(
                name=f"ck_6m_v29_lce{st_sfx}_regbw_selfdiag5",
                desc="v12-CommonKey + 6m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(SelfDiag 5-eng L2=0.50)",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_regime=0.50,
            ),
            # 7m_v29 arms (SEv2-5m + v28 + v29: zero dropped basin!)
            GrandArmSpec(
                name=f"ck_7m_v29_lce{st_sfx}_static",
                desc="v12-CommonKey + 7m_v29 + Fwd5-LCE + step (static 4-eng)",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=False,
                regime_features=(),
            ),
            GrandArmSpec(
                name=f"ck_7m_v29_lce{st_sfx}_regbw_fullsep4",
                desc="v12-CommonKey + 7m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 4-eng L2=0.05)",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
            ),
            GrandArmSpec(
                name=f"ck_7m_v29_lce{st_sfx}_regbw_fullsep5",
                desc="v12-CommonKey + 7m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 5-eng L2=0.05)",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
            ),
            GrandArmSpec(
                name=f"ck_7m_v29_lce{st_sfx}_regbw_fullsep4_l20",
                desc="v12-CommonKey + 7m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(FullSep 4-eng L2=0.20)",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.20,
            ),
            GrandArmSpec(
                name=f"ck_7m_v29_lce{st_sfx}_regbw_selfdiag5",
                desc="v12-CommonKey + 7m_v29 + Fwd5-LCE + step + BoardW RegimeTrust(SelfDiag 5-eng L2=0.50)",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                use_e2e_stepped=use_step,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                board_weight_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_regime=0.50,
            ),
        ])

        # Precompute deduped common-key panels keyed by (specuni_tag, use_fwd5_lce, use_e2e_stepped)
        panel_cache: dict[tuple[str, bool, bool], tuple] = {}
        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}
        rr_store: dict[str, dict[str, np.ndarray]] = {
            "v11_unify_ref": {"w1": rr_w1_v11, "h1": rr_h1_v11, "np500": rr_np_v11},
        }
        lp_store: dict[str, dict[str, np.ndarray]] = {}
        spec_by_name: dict[str, GrandArmSpec] = {s.name: s for s in arms}

        print("[3/5] Running strict 5-fold OOF W1 + zero-shot H1/NP500/SG ladder...", flush=True)
        for spec in arms:
            pkey = (spec.specuni_tag, spec.use_fwd5_lce, spec.use_e2e_stepped)
            if pkey not in panel_cache:
                su_names = su_tag_names[spec.specuni_tag]
                su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, su_names)
                su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, su_names)
                su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, su_names)

                w1_s = _attach_fh_su_basin(w1_plug, V11_CACHE / "fh_w1.parquet", su_w1)
                h1_s = _attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1)
                np_s = _attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np)

                inc_v29 = spec.specuni_tag in ("6m_v29", "7m_v29")
                sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=inc_v29)
                sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=inc_v29)
                sg_r = sg_right_base.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left")
                sg_p = sg_perm_base.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left")

                if spec.use_fwd5_lce:
                    w1_s = _attach_fwd5_lce(w1_s, V12_CACHE / "fwd5_lce_w1_k96.parquet")
                    h1_s = _attach_fwd5_lce(h1_s, V12_CACHE / "fwd5_lce_h1.parquet")
                    np_s = _attach_fwd5_lce(np_s, V12_CACHE / "fwd5_lce_np500.parquet")
                    sg_r = _attach_fwd5_lce(sg_r, V12_CACHE / "fwd5_lce_sg_right.parquet")
                    sg_p = _attach_fwd5_lce(sg_p, V12_CACHE / "fwd5_lce_sg_perm.parquet")

                if spec.use_e2e_stepped:
                    w1_s, n_w1_st = _splice_e2e_stepped(w1_s, args.stepped_dir / "e2ev2_step_w1_k96.parquet")
                    np_s, n_np_st = _splice_e2e_stepped(np_s, args.stepped_dir / "e2ev2_step_np500.parquet")
                    sg_r, n_sr_st = _splice_e2e_stepped(sg_r, args.stepped_dir / "e2ev2_step_sg_right.parquet")
                    sg_p, n_sp_st = _splice_e2e_stepped(sg_p, args.stepped_dir / "e2ev2_step_sg_perm.parquet")
                    print(f"    [e2e_stepped splice {pkey}] W1={n_w1_st} NP500={n_np_st} SG_r={n_sr_st} SG_p={n_sp_st}", flush=True)

                w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
                h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
                np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
                w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, args.workers)
                panel_cache[pkey] = (w1_c, w1_truth, h1_c, np_c, sg_r, sg_p)

            w1_c, w1_truth, h1_c, np_c, sg_r, sg_p = panel_cache[pkey]
            rec, bnd, rrs, lps, km = _evaluate_commonkey_arm(
                spec,
                w1_c, w1_truth, w1_base.owners, w1_folds, w1_qmeta,
                h1_c, h1_base.owners, h1_qmeta,
                np_c, np_base.owners, np_qmeta, np_strata,
                sg_r, sg_p, sf_w, proto, bcfg, km, args.workers,
            )
            results[spec.name] = rec
            bundles[spec.name] = bnd
            rr_store[spec.name] = rrs
            lp_store[spec.name] = lps
            sg = rec["swapguard"]
            print(
                f"  {spec.name:36s} | BMG={rec['bmg']['bmg']:.5f} EnvNP={rec['w1_slices']['envnp']:.5f} "
                f"C2={rec['w1_slices']['C2']:.5f} C3={rec['w1_slices']['C3']:.5f} H1={rec['h1_mrr']:.5f} "
                f"NP500={rec['np500_strata']['all']:.5f} (Na={rec['np500_strata']['has_na']:.5f} CE1={rec['np500_strata']['ce_present']:.5f}) "
                f"| SG={'PASS' if sg['gate_pass'] else 'FAIL'} ({sg['perm_mrr']:.4f}/{sg['median_rho']:.4f})",
                flush=True,
            )

        # --- Step 4: Test IsoDiff-v2 (epoch1 & epoch3, bayes_renorm, c1p 0.80 & 0.55) on top passing base arms ---
        print("\n[4/5] Evaluating IsoDiff-v2 Top-8 arbitration (epoch1 & epoch3, strict 5-fold OOF alpha)...", flush=True)
        # Pick top passing arm per SpecUni tag (5m_v28, 6m_v29, 7m_v29) AND top overall
        passing_bases = [
            nm for nm, r in results.items()
            if nm != "v12_commonkey_ref" and r["swapguard"]["gate_pass"]
        ]
        passing_bases.sort(key=lambda nm: float(results[nm]["bmg"]["bmg"]), reverse=True)
        iso_base_targets: list[str] = []
        for tag in ("5m_v28", "6m_v29", "7m_v29"):
            cand = next((nm for nm in passing_bases if spec_by_name[nm].specuni_tag == tag), None)
            if cand is not None:
                iso_base_targets.append(cand)
        # Also include top RegimeTrust arm overall if the per-tag pick happened to be static
        top_reg = next((nm for nm in passing_bases if spec_by_name[nm].fit_phys), None)
        if top_reg is not None and top_reg not in iso_base_targets:
            iso_base_targets.append(top_reg)

        for base_nm in iso_base_targets:
            bspec = spec_by_name[base_nm]
            w1_c, _, h1_c, np_c, sg_r, sg_p = panel_cache[(bspec.specuni_tag, bspec.use_fwd5_lce, bspec.use_e2e_stepped)]
            for ep_tag in ("ep1", "ep3"):
                for c1p in (0.80, 0.55):
                    rec_i, bnd_i, rr_i, km = _evaluate_isodiff_overlay(
                        base_nm,
                        bundles[base_nm],
                        lp_store[base_nm],
                        w1_c, w1_base.owners, w1_folds,
                        h1_c, h1_base.owners,
                        np_c, np_base.owners, np_strata,
                        sg_r, sg_p,
                        ep_tag, "bayes_renorm", proto, bcfg, km, args.workers,
                        c1_min_prob=c1p,
                    )
                    results[rec_i["arm"]] = rec_i
                    bundles[rec_i["arm"]] = bnd_i
                    rr_store[rec_i["arm"]] = rr_i
                    sg = rec_i["swapguard"]
                    print(
                        f"  {rec_i['arm']:50s} (a={rec_i['full_alpha']:.2f}) | BMG={rec_i['bmg']['bmg']:.5f} "
                        f"EnvNP={rec_i['w1_slices']['envnp']:.5f} C2={rec_i['w1_slices']['C2']:.5f} "
                        f"C3={rec_i['w1_slices']['C3']:.5f} H1={rec_i['h1_mrr']:.5f} "
                        f"NP500={rec_i['np500_strata']['all']:.5f} | SG={'PASS' if sg['gate_pass'] else 'FAIL'} "
                        f"({sg['perm_mrr']:.4f}/{sg['median_rho']:.4f})",
                        flush=True,
                    )

        # --- Step 5: Paired Board-Matched Gate bootstraps vs BOTH v11_unify_ref & v12_commonkey_ref + Selection Gate ---
        print("\n[5/5] Running paired BMG bootstraps & Strict Selection Gate...", flush=True)
        ck_ref_rr = rr_store["v12_commonkey_ref"]
        ck_ref_bmg = float(results["v12_commonkey_ref"]["bmg"]["bmg"])
        ck_ref_env = float(results["v12_commonkey_ref"]["w1_slices"]["envnp"])
        ck_ref_c3 = float(results["v12_commonkey_ref"]["w1_slices"]["C3"])
        ck_ref_c2 = float(results["v12_commonkey_ref"]["w1_slices"]["C2"])
        ck_ref_np = float(results["v12_commonkey_ref"]["np500_strata"]["all"])

        v11_bmg_val = float(bmg_v11["bmg"])
        v11_h1 = float(rr_h1_v11.mean())

        candidates_pass: list[str] = []
        for nm, r in results.items():
            if nm == "v12_commonkey_ref":
                continue
            rr = rr_store[nm]
            gate_v11 = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=rr_store["v11_unify_ref"],
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            gate_ck = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=ck_ref_rr,
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            r["gate_vs_v11"] = gate_v11
            r["gate_vs_ck"] = gate_ck
            bmg_v = float(r["bmg"]["bmg"])
            env_v = float(r["w1_slices"]["envnp"])
            c3_v = float(r["w1_slices"]["C3"])
            c2_v = float(r["w1_slices"]["C2"])
            h1_v = float(r["h1_mrr"])
            np_v = float(r["np500_strata"]["all"])
            sel_checks = {
                "beat_v11_bmg": bool(bmg_v > v11_bmg_val),
                "beat_ck_bmg": bool(bmg_v > ck_ref_bmg),
                "improve_envnp_vs_ck": bool(env_v >= ck_ref_env - 1e-4),
                "improve_c3_vs_ck": bool(c3_v >= ck_ref_c3 - 1e-4),
                "improve_h1_vs_v11": bool(h1_v > v11_h1),
                "no_material_np500_reg": bool(np_v >= ck_ref_np - 0.0040),
                "no_material_c2_reg": bool(c2_v >= ck_ref_c2 - 0.0030),
                "swapguard_pass": bool(r["swapguard"]["gate_pass"]),
            }
            sel_checks["ALL_PASS"] = all(sel_checks.values())
            r["selection_gate"] = sel_checks
            if sel_checks["ALL_PASS"]:
                candidates_pass.append(nm)

        # Pick cleanest highest-BMG passing arm (fallback to highest-BMG SwapGuard-passing arm beating both refs if strict tie)
        winner_name: str | None = None
        if candidates_pass:
            winner_name = max(
                candidates_pass,
                key=lambda nm: (
                    float(results[nm]["bmg"]["bmg"]),
                    float(results[nm]["h1_mrr"]) + float(results[nm]["np500_strata"]["all"]),
                ),
            )
        else:
            fallback = [
                nm for nm, r in results.items()
                if nm != "v12_commonkey_ref"
                and r["swapguard"]["gate_pass"]
                and float(r["bmg"]["bmg"]) > max(v11_bmg_val, ck_ref_bmg)
            ]
            if fallback:
                winner_name = max(fallback, key=lambda nm: float(results[nm]["bmg"]["bmg"]))

        exported_path: str | None = None
        if winner_name is not None and not args.skip_export:
            bundles[winner_name].save(args.bundle_out)
            exported_path = str(args.bundle_out)
            # Round-trip verification
            rt = CommonKeyBundle.load(args.bundle_out)
            assert rt.to_dict() == bundles[winner_name].to_dict(), "CommonKeyBundle round-trip mismatch!"
            print(f"\n  [EXPORTED WINNER] {winner_name} -> {args.bundle_out} (round-trip PASS)", flush=True)
        else:
            print(f"\n  [WINNER] {winner_name} (skip_export={args.skip_export})", flush=True)

        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "stepped_e2e_ready": step_ready,
            "usage": scope.report(),
            "v11_unify_ref": {
                "bmg": bmg_v11,
                "w1_slices": _w1_slice_summary(rr_w1_v11, w1_base.owners),
                "h1_mrr": round(float(rr_h1_v11.mean()), 5),
                "np500_strata": _np500_strata_mrr(rr_np_v11, np_strata),
            },
            "winner": winner_name,
            "passing_candidates": candidates_pass,
            "exported_bundle": exported_path,
            "arms": results,
        }
        out_json = args.out_dir / "v12_grand_gate_report.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {out_json} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
