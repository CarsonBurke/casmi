"""Fit & evaluate `v12-Unify` (Gap A Zero-Shift/Gated Arm2 + Gap B WF+CF OOD Blend & cf_v12 + SwapGuard).

Strict compliance:
  - ZERO sealed H2 access (every path guarded by `check_unsealed`),
  - ZERO NIST, ZERO `pc_sids`, ZERO DB popularity priors (`assert_no_forbidden_features`),
  - Low-DOF, L2-regularized, monotone-constrained fit strictly via 5-fold family-grouped OOF CV
    on `W1 ALL` (`2,736q`: `C1+C2+C3`),
  - Zero-fit evaluation on `H1` (`154q`, `0%-CE` Orbitrap), `NP500` (`500q` overall +
    `[M+Na]+` `n=174`, `has_negative=True` `n=136`, `ce_present=False` `n=320`, `ce_present=True` `n=180`),
    and `SwapGuard` (`NP500-perm`: `perm <= 0.100, med_rho <= 0.250`),
  - Exact 5,000-draw paired family-cluster bootstraps vs BOTH deployed `v8-release` (`0.526` LB)
    AND incumbent `v11-Unify` (`configs/v11_unify_bundle.json`, evaluated identically on the same folds/panels).
"""

from __future__ import annotations

import argparse
import dataclasses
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
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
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
    UnifiedPanel,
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
    DATA,
    SEV2_5M_V28_NAMES,
    SEV2_7M_NAMES,
    V8_E0_DIR,
    _attach_fh_and_specuni,
    _build_truth_mask,
    _c3_hyp_diagnostics,
    _eval_swapguard,
    _fmt_boot,
    _load_np500_strata,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _v8_e0_plugins,
    _v11_plugins,
)

E2E_ENGINES: tuple[str, ...] = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family")
E2E_WEIGHTS: tuple[float, ...] = (0.25, 0.25, 0.10, 0.40)

# Verified Zero-Shift & Gated Arm2 feature sets
ARM2_V11_HYB_CF: tuple[str, ...] = (
    "inc_rank_adv",
    "s2_hm_gap",
    "pm_hm_gap",
    "h1_m_level",
    "pq_m1_level",
    "su_m1_level",
    "u_m1_margin_z",
    "c1_m1_prob",
)
ARM2_V12_INCG_1C: tuple[str, ...] = (
    "inc_g",
    "pm_hm_gap",
    "top1_phys_pos",
    "h1_m_level",
    "sunr_m1_level",
    "u_m1_margin_z",
    "c1_strong",
)
ARM2_V12_HYBG_1C: tuple[str, ...] = (
    "inc_g",
    "s2_g",
    "pm_hm_gap",
    "top1_phys_pos",
    "h1_m_level",
    "sunr_m1_level",
    "u_m1_margin_z",
    "c1_strong",
)
ARM2_V12_PURE_1C: tuple[str, ...] = (
    "pm_hm_gap",
    "top1_phys_pos",
    "h1_m_level",
    "sunr_m1_level",
    "u_m1_margin_z",
    "c1_strong",
)
ARM2_V12_INCG_E2E: tuple[str, ...] = (
    "inc_g",
    "pm_hm_gap",
    "top1_phys_pos",
    "e2e1_pos",
    "h1_m_level",
    "sunr_m1_level",
    "u_m1_margin_z",
    "c1_strong",
)
ARM2_V12_GPOS: tuple[str, ...] = (
    "inc_g",
    "s2_g",
    "pm_pos",
    "pm1_pos",
    "su1_pos",
    "e2e1_pos",
    "h1_m_level",
    "u_m1_margin_z",
    "c1_strong",
)
ARM2_V12_PURE_POS: tuple[str, ...] = (
    "pm_pos",
    "pm1_pos",
    "su1_pos",
    "e2e1_pos",
    "h1_m_level",
    "u_m1_margin_z",
    "c1_strong",
)


@dataclass(frozen=True)
class V12ArmSpec:
    name: str
    desc: str
    specuni_tag: str  # "5m_v28" or "7m"
    arm1_mode: str  # "v11_cf", "cf_v12", "blend_wf11_cf12", "blend_wf12_cf12"
    arm2_feature_names: tuple[str, ...]
    c3_absence_damping: float = 0.85
    cf_blend_base: float = 0.35
    cf_blend_ood: float = 0.50
    l2_pi: float = 0.02


def _make_phys() -> PurePhysicsModel:
    return PurePhysicsModel(
        engine_cols=E2E_ENGINES,
        weights=E2E_WEIGHTS,
        alpha_bilat=1.0,
        w_su_inv_ortho=0.05,
        formula_local_cols=(),
        align_partial_coverage=True,
    )


def _fit_arm1_for_mode(
    arm1_mode: str,
    slots: pl.DataFrame,
    truth: np.ndarray,
    owners: pl.DataFrame,
    phys: PurePhysicsModel,
    sf_weights: slotfill.Weights,
    *,
    cf_blend_base: float = 0.35,
    cf_blend_ood: float = 0.50,
) -> Arm1WithinFormulaModel:
    if arm1_mode == "v11_cf":
        return Arm1WithinFormulaModel.fit(
            slots,
            truth,
            owners,
            physics_model=phys,
            slotfill_weights=sf_weights,
            extra_plugin_cols=("c1_prob",),
            l2=0.05,
            use_class_weights=True,
            fit_hyp_upgrade=True,
            cross_formula_member=True,
            fit_hyp_fh=True,
            null_safe_f0=True,
            additive_phys=True,
            score_written_hyp_phys=True,
        )
    cf12 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=phys,
        slotfill_weights=sf_weights,
        extra_plugin_cols=("c1_prob",),
        l2=0.05,
        use_class_weights=True,
        fit_hyp_upgrade=True,
        cross_formula_member=True,
        fit_hyp_fh=True,
        null_safe_f0=True,
        additive_phys=True,
        score_written_hyp_phys=True,
        use_r5_corr_pq_q=True,
        fit_pq_ood=True,
        cf_v12_mode=True,
    )
    if arm1_mode == "cf_v12":
        return cf12
    if arm1_mode in ("blend_wf11_cf12", "blend_wf12_cf12"):
        wf_v12 = arm1_mode == "blend_wf12_cf12"
        wf_anc = Arm1WithinFormulaModel.fit(
            slots,
            truth,
            owners,
            physics_model=phys,
            slotfill_weights=sf_weights,
            extra_plugin_cols=("c1_prob",),
            l2=0.05,
            use_class_weights=True,
            fit_hyp_upgrade=False,
            cross_formula_member=False,
            fit_hyp_fh=False,
            null_safe_f0=True,
            additive_phys=True,
            score_written_hyp_phys=True,
            use_r5_corr_pq_q=wf_v12,
            fit_pq_ood=wf_v12,
            cf_v12_mode=False,
        )
        return dataclasses.replace(
            cf12,
            wf_anchor_model=wf_anc.to_dict(),
            cf_blend_base=float(cf_blend_base),
            cf_blend_ood=float(cf_blend_ood),
        )
    raise ValueError(f"Unknown arm1_mode={arm1_mode!r}")


@dataclass
class _Arm1CacheEntry:
    phys: PurePhysicsModel
    fold_models: list[Arm1WithinFormulaModel]
    fold_tr_applied: list[tuple[pl.DataFrame, np.ndarray, np.ndarray]]
    fold_va_applied: list[tuple[pl.DataFrame, np.ndarray, np.ndarray]]
    full_model: Arm1WithinFormulaModel
    full_tr_applied: tuple[pl.DataFrame, np.ndarray, np.ndarray]
    h1_applied: tuple[pl.DataFrame, np.ndarray, np.ndarray, dict[str, float]]
    np_applied: tuple[pl.DataFrame, np.ndarray, np.ndarray, dict[str, float]]


def _build_arm1_cache(
    arm1_mode: str,
    w1_panel: UnifiedPanel,
    w1_truth: np.ndarray,
    w1_folds: np.ndarray,
    h1_panel: UnifiedPanel,
    np_panel: UnifiedPanel,
    sf_weights: slotfill.Weights,
    *,
    cf_blend_base: float,
    cf_blend_ood: float,
) -> _Arm1CacheEntry:
    phys = _make_phys()
    w1_slots = w1_panel.slots
    w1_owners = w1_panel.owners
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    row_folds = np.array([q_to_fold[int(q)] for q in w1_slots["qid"].to_list()], dtype=np.int32)

    fold_models: list[Arm1WithinFormulaModel] = []
    fold_tr_applied: list[tuple[pl.DataFrame, np.ndarray, np.ndarray]] = []
    fold_va_applied: list[tuple[pl.DataFrame, np.ndarray, np.ndarray]] = []

    for f in range(5):
        tr_m = row_folds != f
        va_m = row_folds == f
        tr_q = w1_owners.filter(pl.Series(w1_folds != f))
        tr_slots = w1_slots.filter(pl.Series(tr_m))
        va_slots = w1_slots.filter(pl.Series(va_m))
        a1 = _fit_arm1_for_mode(
            arm1_mode,
            tr_slots,
            w1_truth[tr_m],
            tr_q,
            phys,
            sf_weights,
            cf_blend_base=cf_blend_base,
            cf_blend_ood=cf_blend_ood,
        )
        m_tr, sc_tr, hm_tr, _ = a1.apply_to_slots(
            tr_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
        )
        m_va, sc_va, hm_va, _ = a1.apply_to_slots(
            va_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
        )
        if "e2e_p_absent" in m_tr.columns:
            m_tr = m_tr.drop("e2e_p_absent")
        if "e2e_p_absent" in m_va.columns:
            m_va = m_va.drop("e2e_p_absent")
        fold_models.append(a1)
        fold_tr_applied.append((m_tr, sc_tr, hm_tr))
        fold_va_applied.append((m_va, sc_va, hm_va))

    full_a1 = _fit_arm1_for_mode(
        arm1_mode,
        w1_slots,
        w1_truth,
        w1_owners,
        phys,
        sf_weights,
        cf_blend_base=cf_blend_base,
        cf_blend_ood=cf_blend_ood,
    )
    m_full, sc_full, hm_full, _ = full_a1.apply_to_slots(
        w1_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    m_h1, sc_h1, hm_h1, d_h1 = full_a1.apply_to_slots(
        h1_panel.slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    m_np, sc_np, hm_np, d_np = full_a1.apply_to_slots(
        np_panel.slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    if "e2e_p_absent" in m_full.columns:
        m_full = m_full.drop("e2e_p_absent")
    if "e2e_p_absent" in m_h1.columns:
        m_h1 = m_h1.drop("e2e_p_absent")
    if "e2e_p_absent" in m_np.columns:
        m_np = m_np.drop("e2e_p_absent")

    return _Arm1CacheEntry(
        phys=phys,
        fold_models=fold_models,
        fold_tr_applied=fold_tr_applied,
        fold_va_applied=fold_va_applied,
        full_model=full_a1,
        full_tr_applied=(m_full, sc_full, hm_full),
        h1_applied=(m_h1, sc_h1, hm_h1, d_h1),
        np_applied=(m_np, sc_np, hm_np, d_np),
    )


def _boot_slices(base_rr: np.ndarray, arm_rr: np.ndarray, fam: np.ndarray, owners_df: pl.DataFrame) -> dict:
    out: dict[str, dict] = {
        "all": paired_family_bootstrap(base_rr, arm_rr, fam, draws=5000, seed=0),
    }
    if "cls" in owners_df.columns:
        cls_arr = owners_df["cls"].to_numpy()
        for c in ("C1", "C2", "C3"):
            m = cls_arr == c
            if m.any():
                out[c] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=1)
    if "is_disjoint" in owners_df.columns:
        m = owners_df["is_disjoint"].to_numpy().astype(bool)
        out["disjoint"] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=2)
    if "pool" in owners_df.columns:
        m = (owners_df["pool"] == "np").to_numpy()
        if m.any():
            out["envnp"] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=3)
    if "weight" in owners_df.columns:
        bw = owners_df["weight"].to_numpy().astype(np.float64)
        out["board_weighted"] = paired_family_bootstrap(base_rr, arm_rr, fam, weights=bw, draws=5000, seed=4)
    return out


def _evaluate_v12_arm(
    spec: V12ArmSpec,
    a1_cache: _Arm1CacheEntry,
    w1_panel: UnifiedPanel,
    w1_truth: np.ndarray,
    w1_folds: np.ndarray,
    h1_panel: UnifiedPanel,
    np_panel: UnifiedPanel,
    np_strata: dict[str, np.ndarray],
    sg_res: dict,
    baselines: dict[str, dict[str, np.ndarray]],
    key_map: dict[str, str],
    workers: int,
) -> tuple[dict, dict[str, np.ndarray], dict[str, str]]:
    t0 = time.monotonic()
    w1_slots = w1_panel.slots
    w1_owners = w1_panel.owners
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    row_folds = np.array([q_to_fold[int(q)] for q in w1_slots["qid"].to_list()], dtype=np.int32)

    oof_scores = np.full(w1_slots.height, np.nan, dtype=np.float64)
    oof_pi_parts: list[pl.DataFrame] = []
    fold_params: list[dict] = []

    for f in range(5):
        tr_m = row_folds != f
        va_m = row_folds == f
        tr_q = w1_owners.filter(pl.Series(w1_folds != f))
        m_tr, sc_tr, hm_tr = a1_cache.fold_tr_applied[f]
        m_va, sc_va, hm_va = a1_cache.fold_va_applied[f]
        a2_f = Arm2CrossChannelInterleave.fit(
            m_tr,
            sc_tr,
            hm_tr,
            w1_truth[tr_m],
            tr_q,
            l2_pi=spec.l2_pi,
            include_fh_hm_gap=False,
            use_post_slotfill_h1_rel=True,
            pi_feature_names=spec.arm2_feature_names,
            c3_absence_damping=spec.c3_absence_damping,
            top_k_sd=25,
            member_gap_col="__u_member",
        )
        sc_f, q_pi_f = a2_f.score(m_va, sc_va, hm_va)
        oof_scores[va_m] = sc_f
        oof_pi_parts.append(q_pi_f)
        a1_f = a1_cache.fold_models[f]
        fold_params.append(
            {
                "fold": f,
                "w_phys": round(a1_f.w_phys, 4),
                "w_phys_q": round(a1_f.w_phys_q, 4),
                "w_pq_ood": round(a1_f.w_pq_ood, 4),
                "w_f0_m": round(a1_f.w_f0_m, 4),
                "w_fh_m": round(a1_f.w_fh_m, 4),
                "w_s2_f": round(a1_f.w_s2_f, 4),
                "w_s_q": round(a1_f.w_s_q, 4),
                "w_c2_lo": round(a1_f.w_c2_lo, 4),
                "w_c2_hi": round(a1_f.w_c2_hi, 4),
                "pi_bias": round(a2_f.pi_bias, 4),
            }
        )

    oof_pi = pl.concat(oof_pi_parts).sort("qid")
    w1_issued, key_map = issue_top25_from_scores(w1_slots, oof_scores, key_map, workers=workers)
    w1_rr, _, key_map = eval_issued_rr(w1_issued, w1_owners, key_map, workers=workers)
    c3_diag = _c3_hyp_diagnostics(w1_slots, oof_scores, w1_owners, oof_pi)

    # Full-W1 Arm2 fit for zero-shot H1, NP500 & production bundle
    m_full, sc_full, hm_full = a1_cache.full_tr_applied
    full_a2 = Arm2CrossChannelInterleave.fit(
        m_full,
        sc_full,
        hm_full,
        w1_truth,
        w1_owners,
        l2_pi=spec.l2_pi,
        include_fh_hm_gap=False,
        use_post_slotfill_h1_rel=True,
        pi_feature_names=spec.arm2_feature_names,
        c3_absence_damping=spec.c3_absence_damping,
        top_k_sd=25,
        member_gap_col="__u_member",
    )
    full_bundle = UnifiedBundle(
        version=f"v12-unify-{spec.name}",
        pure_physics=a1_cache.phys,
        arm1_within_formula=a1_cache.full_model,
        arm2_cross_channel=full_a2,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
    )

    m_h1, sc_h1, hm_h1, d_h1 = a1_cache.h1_applied
    h1_sc, h1_pi = full_a2.score(m_h1, sc_h1, hm_h1)
    h1_iss, key_map = issue_top25_from_scores(h1_panel.slots, h1_sc, key_map, workers=workers)
    h1_rr, _, key_map = eval_issued_rr(h1_iss, h1_panel.owners, key_map, workers=workers)

    m_np, sc_np, hm_np, d_np = a1_cache.np_applied
    np_sc, np_pi = full_a2.score(m_np, sc_np, hm_np)
    np_iss, key_map = issue_top25_from_scores(np_panel.slots, np_sc, key_map, workers=workers)
    np_rr, _, key_map = eval_issued_rr(np_iss, np_panel.owners, key_map, workers=workers)

    w1_fam = w1_owners["family"].to_numpy()
    h1_fam = h1_panel.owners["family"].to_numpy()
    np_fam = np_panel.owners["family"].to_numpy()

    np_strata_vs_v8 = {
        k: paired_family_bootstrap(baselines["np500"]["v8"][m], np_rr[m], np_fam[m], draws=5000, seed=10)
        for k, m in np_strata.items()
    }
    np_strata_vs_v11 = {
        k: paired_family_bootstrap(baselines["np500"]["v11"][m], np_rr[m], np_fam[m], draws=5000, seed=12)
        for k, m in np_strata.items()
    }

    report = {
        "arm": spec.name,
        "desc": spec.desc,
        "specuni_tag": spec.specuni_tag,
        "arm1_mode": spec.arm1_mode,
        "c3_absence_damping": spec.c3_absence_damping,
        "arm2_feature_names": list(spec.arm2_feature_names),
        "wall_s": round(time.monotonic() - t0, 2),
        "w1_oof_vs_v8": _boot_slices(baselines["w1"]["v8"], w1_rr, w1_fam, w1_owners),
        "w1_oof_vs_v11": _boot_slices(baselines["w1"]["v11"], w1_rr, w1_fam, w1_owners),
        "w1_oof_vs_v7": _boot_slices(baselines["w1"]["v7"], w1_rr, w1_fam, w1_owners),
        "w1_c3_diag": c3_diag,
        "h1_vs_v8": paired_family_bootstrap(baselines["h1"]["v8"], h1_rr, h1_fam, draws=5000, seed=20),
        "h1_vs_v11": paired_family_bootstrap(baselines["h1"]["v11"], h1_rr, h1_fam, draws=5000, seed=22),
        "h1_vs_v7": paired_family_bootstrap(baselines["h1"]["v7"], h1_rr, h1_fam, draws=5000, seed=21),
        "h1_diag": {**d_h1, "pi_p50": round(float(h1_pi["pi"].quantile(0.50)), 4)},
        "np500_vs_v8": paired_family_bootstrap(baselines["np500"]["v8"], np_rr, np_fam, draws=5000, seed=30),
        "np500_vs_v11": paired_family_bootstrap(baselines["np500"]["v11"], np_rr, np_fam, draws=5000, seed=32),
        "np500_vs_v7": paired_family_bootstrap(baselines["np500"]["v7"], np_rr, np_fam, draws=5000, seed=31),
        "np500_strata_vs_v8": np_strata_vs_v8,
        "np500_strata_vs_v11": np_strata_vs_v11,
        "np500_diag": {**d_np, "pi_p50": round(float(np_pi["pi"].quantile(0.50)), 4)},
        "swapguard": sg_res,
        "fold_param_stability": fold_params,
        "full_bundle": {
            "version": full_bundle.version,
            "pure_physics": full_bundle.pure_physics.to_dict(),
            "arm1_within_formula": full_bundle.arm1_within_formula.to_dict(),
            "arm2_cross_channel": full_bundle.arm2_cross_channel.to_dict(),
            "slot_fill_weights": full_bundle.slot_fill_weights_rel,
        },
    }
    return report, {"w1": w1_rr, "h1": h1_rr, "np500": np_rr}, key_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v12_arm2_c1_20261203")
    ap.add_argument("--export-bundle", type=Path, default=None, help="Optional path to export winning bundle JSON")
    ap.add_argument("--export-arm", type=str, default=None, help="Arm name to export when --export-bundle is set")
    ap.add_argument("--arms", type=str, default=None, help="Optional comma-separated subset of arm names to run")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
    v11_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v11_unify_bundle.json"))

    t_all = time.monotonic()
    with Scope() as scope:
        print("[1/5] Loading exact v8-release (0.526 LB) & v7-fix (0.518 LB) baselines...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_v8_panel = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8_panel = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (h1_v8_panel, np_v8_panel):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)

        key_map: dict[str, str] = {}
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        w1_v8_aligned = w1_base.owners.select("qid").join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")
        w1_rr_v7 = w1_v8_aligned["control_rr"].to_numpy().astype(np.float64)
        w1_rr_v8 = w1_v8_aligned["candidate_rr"].to_numpy().astype(np.float64)

        h1_rr_v7, _, key_map = eval_issued_rr(h1_v8_panel.base_issued, h1_v8_panel.owners, key_map, workers=args.workers)
        h1_sc_v8, _ = score_bundle(h1_v8_panel.slots, v8_bundle, sf_weights, arm="arm2")
        h1_iss_v8, key_map = issue_top25_from_scores(h1_v8_panel.slots, h1_sc_v8, key_map, workers=args.workers)
        h1_rr_v8, _, key_map = eval_issued_rr(h1_iss_v8, h1_v8_panel.owners, key_map, workers=args.workers)

        np_rr_v7, _, key_map = eval_issued_rr(np_v8_panel.base_issued, np_v8_panel.owners, key_map, workers=args.workers)
        np_sc_v8, _ = score_bundle(np_v8_panel.slots, v8_bundle, sf_weights, arm="arm2")
        np_iss_v8, key_map = issue_top25_from_scores(np_v8_panel.slots, np_sc_v8, key_map, workers=args.workers)
        np_rr_v8, _, key_map = eval_issued_rr(np_iss_v8, np_v8_panel.owners, key_map, workers=args.workers)

        np_strata = _load_np500_strata(np_v8_panel.owners)
        del h1_v8_panel, np_v8_panel
        gc.collect()

        print("[2/5] Loading 100%-covered v11/v12 panels (W1 K=96, H1, NP500, SwapGuard)...", flush=True)
        w1_slots_v11, _ = apply_plugins(w1_base.slots, _v11_plugins(args.cache_dir, "w1"))
        w1_base.slots = w1_slots_v11
        w1_truth, key_map = _build_truth_mask(w1_base.slots, w1_base.owners, key_map, args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)

        h1_v11 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "h1"))
        np_v11 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "np500"))

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_right_base, sg_perm_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_right_base = sg_right_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_perm_base = sg_perm_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left")

        v28_dir = args.cache_dir / "su1m_v28"
        su_cache: dict[str, dict[str, pl.DataFrame]] = {}
        sg_res_by_tag: dict[str, dict] = {}
        phys_ref = _make_phys()
        for tag, names in (("5m_v28", SEV2_5M_V28_NAMES), ("7m", SEV2_7M_NAMES)):
            su_cache[tag] = {
                "w1": _load_specuni_panel_df(args.cache_dir, "w1", names, v28_dir=v28_dir),
                "h1": _load_specuni_panel_df(args.cache_dir, "h1", names, v28_dir=v28_dir),
                "np500": _load_specuni_panel_df(args.cache_dir, "np500", names, v28_dir=v28_dir),
                "sg_r": _load_swapguard_specuni(args.cache_dir, "right", specuni_tag=tag, v28_dir=v28_dir),
                "sg_p": _load_swapguard_specuni(args.cache_dir, "perm", specuni_tag=tag, v28_dir=v28_dir),
            }
            sg_r = sg_right_base.join(su_cache[tag]["sg_r"], on=["qid", "ik14"], how="left", maintain_order="left")
            sg_p = sg_perm_base.join(su_cache[tag]["sg_p"], on=["qid", "ik14"], how="left", maintain_order="left")
            sg_res_by_tag[tag] = _eval_swapguard(phys_ref, sg_r, sg_p)

        # Attach 5m_v28 first and measure exact v11-Unify reference (both 5-fold W1 OOF AND exact committed bundle on H1/NP500)
        print("[3/5] Establishing exact v11-Unify incumbent baseline (5-fold W1 OOF + configs/v11_unify_bundle.json)...", flush=True)
        w1_base.slots = _attach_fh_and_specuni(w1_base.slots, args.cache_dir / "fh_w1.parquet", su_cache["5m_v28"]["w1"])
        h1_v11.slots = _attach_fh_and_specuni(h1_v11.slots, args.cache_dir / "fh_h1.parquet", su_cache["5m_v28"]["h1"])
        np_v11.slots = _attach_fh_and_specuni(np_v11.slots, args.cache_dir / "fh_np500.parquet", su_cache["5m_v28"]["np500"])

        # Exact committed v11-Unify bundle parity check on H1 & NP500
        h1_sc_v11_b, _ = score_bundle(h1_v11.slots.drop("e2e_p_absent"), v11_bundle, sf_weights, arm="arm2")
        h1_iss_v11_b, key_map = issue_top25_from_scores(h1_v11.slots, h1_sc_v11_b, key_map, workers=args.workers)
        h1_rr_v11_b, _, key_map = eval_issued_rr(h1_iss_v11_b, h1_v11.owners, key_map, workers=args.workers)

        np_sc_v11_b, _ = score_bundle(np_v11.slots.drop("e2e_p_absent"), v11_bundle, sf_weights, arm="arm2")
        np_iss_v11_b, key_map = issue_top25_from_scores(np_v11.slots, np_sc_v11_b, key_map, workers=args.workers)
        np_rr_v11_b, _, key_map = eval_issued_rr(np_iss_v11_b, np_v11.owners, key_map, workers=args.workers)

        # Fit v11_ref identically on 5-fold W1 OOF so paired W1 bootstrap vs v11 is exact
        v11_ref_spec = V12ArmSpec(
            name="v11_unify_ref",
            desc="Incumbent v11-Unify (cf_e2ev2_v28_hyb_d90) refit parity reference",
            specuni_tag="5m_v28",
            arm1_mode="v11_cf",
            arm2_feature_names=ARM2_V11_HYB_CF,
            c3_absence_damping=0.90,
        )
        a1_v11_cache = _build_arm1_cache(
            "v11_cf", w1_base, w1_truth, w1_folds, h1_v11, np_v11, sf_weights, cf_blend_base=0.0, cf_blend_ood=0.0
        )
        # Temporary placeholder for v11 in baselines while computing v11_ref itself
        baselines: dict[str, dict[str, np.ndarray]] = {
            "w1": {"v7": w1_rr_v7, "v8": w1_rr_v8, "v11": w1_rr_v8},
            "h1": {"v7": h1_rr_v7, "v8": h1_rr_v8, "v11": h1_rr_v11_b},
            "np500": {"v7": np_rr_v7, "v8": np_rr_v8, "v11": np_rr_v11_b},
        }
        v11_rep, v11_rrs, key_map = _evaluate_v12_arm(
            v11_ref_spec,
            a1_v11_cache,
            w1_base,
            w1_truth,
            w1_folds,
            h1_v11,
            np_v11,
            np_strata,
            sg_res_by_tag["5m_v28"],
            baselines,
            key_map,
            args.workers,
        )
        baselines["w1"]["v11"] = v11_rrs["w1"]
        baselines["h1"]["v11"] = v11_rrs["h1"]
        baselines["np500"]["v11"] = v11_rrs["np500"]
        v11_rep["w1_oof_vs_v11"] = _boot_slices(
            v11_rrs["w1"], v11_rrs["w1"], w1_base.owners["family"].to_numpy(), w1_base.owners
        )
        print(
            f"  v11-Unify exact parity check: W1={v11_rrs['w1'].mean():.5f} | "
            f"H1 refit={v11_rrs['h1'].mean():.5f} vs bundle={h1_rr_v11_b.mean():.5f} | "
            f"NP500 refit={v11_rrs['np500'].mean():.5f} vs bundle={np_rr_v11_b.mean():.5f}",
            flush=True,
        )
        del a1_v11_cache
        gc.collect()

        arms: list[V12ArmSpec] = [
            # --- GROUP A: OOD-Adaptive WF+CF Blend (wf_v11 + cf_v12; 0.35+0.50*(1-g)) + Clean 1-Copy Arm2 ---
            V12ArmSpec(
                name="v12_blend_incg1c_d90",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Gated-Inc 1c Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.90,
            ),
            V12ArmSpec(
                name="v12_blend_incg1c_d85",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Gated-Inc 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.85,
            ),
            V12ArmSpec(
                name="v12_blend_incg1c_d80",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Gated-Inc 1c Arm2, d=0.80",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.80,
            ),
            V12ArmSpec(
                name="v12_blend_hybg1c_d85",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Gated-Hyb 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_HYBG_1C,
                c3_absence_damping=0.85,
            ),
            V12ArmSpec(
                name="v12_blend_hybg1c_d80",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Gated-Hyb 1c Arm2, d=0.80",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_HYBG_1C,
                c3_absence_damping=0.80,
            ),
            V12ArmSpec(
                name="v12_blend_incge2e_d85",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Gated-Inc+E2E1 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_E2E,
                c3_absence_damping=0.85,
            ),
            V12ArmSpec(
                name="v12_blend_pure1c_d90",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Pure Zero-Shift 1c Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_PURE_1C,
                c3_absence_damping=0.90,
            ),
            V12ArmSpec(
                name="v12_blend_pure1c_d80",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.35/0.50) + Pure Zero-Shift 1c Arm2, d=0.80",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_PURE_1C,
                c3_absence_damping=0.80,
            ),
            # --- GROUP B: Higher-CF OOD Blends (wf_v11 + cf_v12; 0.50/0.45, 0.65/0.35, 0.75/0.25) ---
            V12ArmSpec(
                name="v12_blend50_incg1c_d90",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.50/0.45) + Gated-Inc 1c Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.90,
                cf_blend_base=0.50,
                cf_blend_ood=0.45,
            ),
            V12ArmSpec(
                name="v12_blend50_incg1c_d85",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.50/0.45) + Gated-Inc 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.85,
                cf_blend_base=0.50,
                cf_blend_ood=0.45,
            ),
            V12ArmSpec(
                name="v12_blend50_pure1c_d90",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.50/0.45) + Pure Zero-Shift 1c Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_PURE_1C,
                c3_absence_damping=0.90,
                cf_blend_base=0.50,
                cf_blend_ood=0.45,
            ),
            V12ArmSpec(
                name="v12_blend65_incg1c_d90",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.65/0.35) + Gated-Inc 1c Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.90,
                cf_blend_base=0.65,
                cf_blend_ood=0.35,
            ),
            V12ArmSpec(
                name="v12_blend65_incg1c_d85",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.65/0.35) + Gated-Inc 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.85,
                cf_blend_base=0.65,
                cf_blend_ood=0.35,
            ),
            V12ArmSpec(
                name="v12_blend75_incg1c_d85",
                desc="v12 OOD Blend(wf_v11, cf_v12; 0.75/0.25) + Gated-Inc 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="blend_wf11_cf12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.85,
                cf_blend_base=0.75,
                cf_blend_ood=0.25,
            ),
            # --- GROUP C: Standalone cf_v12 (Max W1/C2/H1 Pareto Anchors) ---
            V12ArmSpec(
                name="v12_cf_incg1c_d85",
                desc="v12 Standalone cf_v12 + Gated-Inc 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="cf_v12",
                arm2_feature_names=ARM2_V12_INCG_1C,
                c3_absence_damping=0.85,
            ),
            V12ArmSpec(
                name="v12_cf_hybg1c_d85",
                desc="v12 Standalone cf_v12 + Gated-Hyb 1c Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="cf_v12",
                arm2_feature_names=ARM2_V12_HYBG_1C,
                c3_absence_damping=0.85,
            ),
            V12ArmSpec(
                name="v12_cf_pure1c_d90",
                desc="v12 Standalone cf_v12 + Pure Zero-Shift 1c Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="cf_v12",
                arm2_feature_names=ARM2_V12_PURE_1C,
                c3_absence_damping=0.90,
            ),
            V12ArmSpec(
                name="v12_cf_gpos_d85",
                desc="v12 Standalone cf_v12 + Gated-Pos Arm2, d=0.85",
                specuni_tag="5m_v28",
                arm1_mode="cf_v12",
                arm2_feature_names=ARM2_V12_GPOS,
                c3_absence_damping=0.85,
            ),
            V12ArmSpec(
                name="v12_cf_purepos_d90",
                desc="v12 Standalone cf_v12 + Pure-Pos Arm2, d=0.90",
                specuni_tag="5m_v28",
                arm1_mode="cf_v12",
                arm2_feature_names=ARM2_V12_PURE_POS,
                c3_absence_damping=0.90,
            ),
        ]
        if args.arms:
            wanted = {a.strip() for a in args.arms.split(",") if a.strip()}
            arms = [a for a in arms if a.name in wanted]
            if not arms:
                raise ValueError(f"No matching arms for --arms={args.arms!r}")

        print(f"[4/5] Evaluating {len(arms)} v12 arms via 5-fold W1 OOF + Zero-Shot H1/NP500/SwapGuard...", flush=True)
        all_reports: dict[str, dict] = {"v11_unify_ref": v11_rep}
        cur_tag = "5m_v28"
        arm1_caches: dict[tuple[str, str, float, float], _Arm1CacheEntry] = {}

        for spec in arms:
            if spec.specuni_tag != cur_tag:
                arm1_caches.clear()
                gc.collect()
                su = su_cache[spec.specuni_tag]
                w1_base.slots = _attach_fh_and_specuni(w1_base.slots, args.cache_dir / "fh_w1.parquet", su["w1"])
                h1_v11.slots = _attach_fh_and_specuni(h1_v11.slots, args.cache_dir / "fh_h1.parquet", su["h1"])
                np_v11.slots = _attach_fh_and_specuni(np_v11.slots, args.cache_dir / "fh_np500.parquet", su["np500"])
                cur_tag = spec.specuni_tag

            ckey = (spec.specuni_tag, spec.arm1_mode, spec.cf_blend_base, spec.cf_blend_ood)
            if ckey not in arm1_caches:
                arm1_caches.clear()
                gc.collect()
                arm1_caches[ckey] = _build_arm1_cache(
                    spec.arm1_mode,
                    w1_base,
                    w1_truth,
                    w1_folds,
                    h1_v11,
                    np_v11,
                    sf_weights,
                    cf_blend_base=spec.cf_blend_base,
                    cf_blend_ood=spec.cf_blend_ood,
                )

            rep, _, key_map = _evaluate_v12_arm(
                spec,
                arm1_caches[ckey],
                w1_base,
                w1_truth,
                w1_folds,
                h1_v11,
                np_v11,
                np_strata,
                sg_res_by_tag[spec.specuni_tag],
                baselines,
                key_map,
                args.workers,
            )
            all_reports[spec.name] = rep
            w1v8 = rep["w1_oof_vs_v8"]
            w1v11 = rep["w1_oof_vs_v11"]
            sg = rep["swapguard"]
            c3d = rep["w1_c3_diag"]
            print(
                f"  [{spec.name:22s}] W1={w1v8['all']['arm']:.5f} (vs v8 {w1v8['all']['delta']:+.5f}, vs v11 {w1v11['all']['delta']:+.5f}) | "
                f"Disj={w1v8['disjoint']['arm']:.5f} C1={w1v8['C1']['arm']:.5f}({w1v11['C1']['delta']:+.5f}) "
                f"C2={w1v8['C2']['arm']:.5f} C3={w1v8['C3']['arm']:.5f}(h1={c3d['hyp_at_1_c3']:.3f}) BW={w1v8['board_weighted']['arm']:.5f} | "
                f"H1={_fmt_boot(rep['h1_vs_v11'])} | NP500={_fmt_boot(rep['np500_vs_v11'])} "
                f"[Na]={rep['np500_strata_vs_v11']['has_na']['arm']:.5f}({rep['np500_strata_vs_v11']['has_na']['delta']:+.5f}) "
                f"Neg={rep['np500_strata_vs_v11']['has_negative']['arm']:.5f} CE0={rep['np500_strata_vs_v11']['ce_absent']['arm']:.5f} | "
                f"SG={sg['right_mrr']:.5f}/{sg['perm_mrr']:.5f}/{sg['median_rho']:.4f} {'PASS' if sg['gate_pass'] else 'FAIL'}",
                flush=True,
            )

        summary = {
            "wall_s": round(time.monotonic() - t_all, 2),
            "usage": scope.report(),
            "baselines": {
                "w1_v7": round(float(w1_rr_v7.mean()), 5),
                "w1_v8": round(float(w1_rr_v8.mean()), 5),
                "w1_v11": round(float(baselines["w1"]["v11"].mean()), 5),
                "h1_v7": round(float(h1_rr_v7.mean()), 5),
                "h1_v8": round(float(h1_rr_v8.mean()), 5),
                "h1_v11": round(float(baselines["h1"]["v11"].mean()), 5),
                "h1_v11_bundle": round(float(h1_rr_v11_b.mean()), 5),
                "np500_v7": round(float(np_rr_v7.mean()), 5),
                "np500_v8": round(float(np_rr_v8.mean()), 5),
                "np500_v11": round(float(baselines["np500"]["v11"].mean()), 5),
                "np500_v11_bundle": round(float(np_rr_v11_b.mean()), 5),
                "np500_na_v8": round(float(np_rr_v8[np_strata["has_na"]].mean()), 5),
                "np500_na_v11": round(float(baselines["np500"]["v11"][np_strata["has_na"]].mean()), 5),
                "np500_neg_v8": round(float(np_rr_v8[np_strata["has_negative"]].mean()), 5),
                "np500_neg_v11": round(float(baselines["np500"]["v11"][np_strata["has_negative"]].mean()), 5),
                "np500_ce0_v8": round(float(np_rr_v8[np_strata["ce_absent"]].mean()), 5),
                "np500_ce0_v11": round(float(baselines["np500"]["v11"][np_strata["ce_absent"]].mean()), 5),
                "np500_ce1_v8": round(float(np_rr_v8[np_strata["ce_present"]].mean()), 5),
                "np500_ce1_v11": round(float(baselines["np500"]["v11"][np_strata["ce_present"]].mean()), 5),
            },
            "arms": all_reports,
        }
        out_json = args.out_dir / "v12_unify_gate_report.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
        if args.export_bundle is not None:
            exp_name = args.export_arm or next(k for k in all_reports if k != "v11_unify_ref")
            if exp_name not in all_reports:
                raise KeyError(f"--export-arm {exp_name!r} not in evaluated arms: {list(all_reports)}")
            save_artifact(args.export_bundle, all_reports[exp_name]["full_bundle"])
            print(f"[5/5] Exported winning bundle ({exp_name}) to {args.export_bundle}", flush=True)
        print(f"[5/5] Saved full multi-channel gate report to {out_json} in {summary['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
