"""Fit & evaluate Track E: Regime-Conditioned Non-Scalar Engine Trust + Fresh `v12` Engines
(`SpecUni v29-CleanScratch` + `Forward-v5 Anchored Latent-CE`).

Cleanly separates:
  (a) Engine upgrades (`+SpecUni v29` 6m budget-matched swap & 7m, `+Forward-v5 Anchored Latent-CE`)
      under static weights vs learned static weights (`B = 0`), AND
  (b) Strictly candidate-symmetric query-level regime gating (`w_m(q) = softmax(a_m + delta_clip * tanh(B_m @ z_regime(q) / delta_clip))`)
      fit strictly inside 5-fold W1 family-grouped OOF CV and evaluated zero-shot on `H1`, `NP500`, and `SwapGuard`.

Strict compliance:
  - ZERO sealed H2 access (`check_unsealed` on every path),
  - ZERO NIST, ZERO `pc_sids`, ZERO DB popularity priors (`assert_no_forbidden_features`),
  - Exact 5,000-draw paired family-cluster bootstraps vs BOTH `v11-Unify` (`configs/v11_unify_bundle.json`)
    AND `v12_blend75` (`configs/v12_unify_bundle.json`) + `v8-release` (`0.526` LB).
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
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    REGIME_ACQ_COLS,
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    compute_specuni_basin_std,
    extract_query_acquisition_features,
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
    V8_E0_DIR,
    _attach_fh_and_specuni,
    _build_truth_mask,
    _c3_hyp_diagnostics,
    _combine_specuni_from_per_model,
    _eval_swapguard,
    _fmt_boot,
    _load_np500_strata,
    _load_per_model_npz,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_unify.fit_eval_v12_unify import (  # noqa: E402
    ARM2_V11_HYB_CF,
    ARM2_V12_INCG_1C,
    E2E_ENGINES,
    E2E_WEIGHTS,
)

V29_NAME = "v29_clean_scratch_sev2_pf3"
V29_LIVE_DIR = DATA / "tmp/specuni_v29_clean_scratch_20261203/live_v10"

# Budget-matched 6-model SpecUni swap: +v29 replacing d10x3
SEV2_6M_V29_SWAP_NAMES: tuple[str, ...] = (
    "v26_physics_sev2_pf3",
    "data10x_v1_sev2_pf3",
    "v25_freshtrunk_sev2_pf3",
    "v7_arch_sev2_pf3",
    "v28_scratch_v26_sev2_pf3",
    V29_NAME,
)
# 7-model SpecUni: SEv2-5m + v28 + v29
SEV2_7M_V29_NAMES: tuple[str, ...] = (
    "v26_physics_sev2_pf3",
    "data10x_v1_sev2_pf3",
    "v25_freshtrunk_sev2_pf3",
    "v7_arch_sev2_pf3",
    "data10x_v3_sev2_pf3",
    "v28_scratch_v26_sev2_pf3",
    V29_NAME,
)

ENGINES_4: tuple[str, ...] = E2E_ENGINES
WEIGHTS_4: tuple[float, ...] = E2E_WEIGHTS
ENGINES_5: tuple[str, ...] = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd5_eff", "fwd45_eff")
WEIGHTS_5: tuple[float, ...] = (0.25, 0.25, 0.10, 0.26, 0.14)

# Principled low-DOF candidate-symmetric regime feature sets
REGIME_ACQ_ONLY: tuple[str, ...] = (
    "has_na",
    "has_neg",
    "is_dual_pol",
    "ce_absent",
    "is_stepped_ce",
    "log_pmz",
)
REGIME_SELFDIAG_ONLY: tuple[str, ...] = (
    "c1_strong",
    "su_rag_span",
    "tc_rag_span",
    "fwd5_expl_top10",
    "su_basin_std",
)
REGIME_FULL_CORE: tuple[str, ...] = (
    "has_na",
    "has_neg",
    "is_dual_pol",
    "ce_absent",
    "is_stepped_ce",
    "log_pmz",
    "c1_strong",
    "rag_activity",
    "fwd5_expl_top10",
    "su_basin_std",
)
REGIME_FULL_CONSENSUS: tuple[str, ...] = (
    *REGIME_FULL_CORE,
    "agree_su",
    "agree_e2e",
    "agree_tc",
    "agree_fwd",
)
REGIME_FULL_PEAKS: tuple[str, ...] = (
    *REGIME_FULL_CORE,
    "log_n_peaks",
    "fwd5_lce_shift",
)
REGIME_FULL_SEP: tuple[str, ...] = (
    "has_na",
    "has_neg",
    "is_dual_pol",
    "ce_absent",
    "is_stepped_ce",
    "log_pmz",
    "c1_strong",
    "su_rag_span",
    "tc_rag_span",
    "fwd5_expl_top10",
    "su_basin_std",
)


@dataclass(frozen=True)
class TrackEArmSpec:
    name: str
    desc: str
    specuni_tag: str  # "5m_v28", "6m_v29", "7m_v29"
    use_fwd5_lce: bool
    engine_cols: tuple[str, ...] = ENGINES_4
    prior_weights: tuple[float, ...] = WEIGHTS_4
    fit_phys: bool = False  # False -> fixed static weights; True -> fit_regime (even with empty features -> learned static)
    regime_features: tuple[str, ...] = ()
    l2_bias: float = 0.25
    l2_regime: float = 0.50
    fix_bias: bool = False
    regime_min_share: float = 0.04
    regime_delta_clip: float = 1.5
    arm1_mode: str = "blend_wf11_cf12"
    cf_blend_base: float = 0.75
    cf_blend_ood: float = 0.25
    arm2_feature_names: tuple[str, ...] = ARM2_V12_INCG_1C
    c3_absence_damping: float = 0.85


def _load_per_model_with_v29(
    v11_cache: Path,
    v12_cache: Path,
    panel: str,
) -> tuple[pl.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Load `(keys_df, per_model_dict)` merging v11 SpecUni caches + v28 + fresh v29."""
    v28_dir = v11_cache / "su1m_v28"
    if panel == "w1":
        k96_dir = v11_cache / "su7m_w1_k96"
        keys_df = pl.read_parquet(check_unsealed(k96_dir / "cands_keys.parquet")).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        pm = _load_per_model_npz(k96_dir / "per_model.npz")
        v29_dir = v12_cache / "su1m_v29/w1_k96"
        if (v29_dir / "per_model.npz").is_file():
            v29_keys = pl.read_parquet(check_unsealed(v29_dir / "cands_keys.parquet")).select(
                pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
            )
            v29_pm = _load_per_model_npz(v29_dir / "per_model.npz")
            m_dict = next(iter(v29_pm.values()))
            if v29_keys.equals(keys_df):
                pm[V29_NAME] = m_dict
            else:
                tmp = v29_keys.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in m_dict.items()])
                al = keys_df.join(tmp.unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
                pm[V29_NAME] = {f: al[f].fill_null(np.nan).to_numpy() for f in m_dict}
        return keys_df, pm

    sub = "h1" if panel == "h1" else "np500"
    base_dir = check_unsealed(v11_cache / f"su6m_{sub}/{sub}")
    keys_df = pl.read_parquet(base_dir / "scored_slate.parquet", columns=["qid", "ik14"]).with_columns(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    pm = _load_per_model_npz(base_dir / "per_model.npz")

    # Merge v28
    v28_pm_p = v28_dir / f"{sub}/per_model.npz"
    if v28_pm_p.is_file():
        v28_keys = pl.read_parquet(v28_dir / f"{sub}/scored_slate.parquet", columns=["qid", "ik14"]).with_columns(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        v28_pm = _load_per_model_npz(v28_pm_p)
        if v28_keys.equals(keys_df):
            pm.update(v28_pm)
        else:
            for nm, d in v28_pm.items():
                tmp = v28_keys.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in d.items()])
                al = keys_df.join(tmp.unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
                pm[nm] = {f: al[f].fill_null(np.nan).to_numpy() for f in d}

    # Merge v29 (from v12_cache if present, else live_v10 exact-matched cache)
    v29_p_candidates = [
        (v12_cache / f"su1m_v29/{sub}/per_model.npz", v12_cache / f"su1m_v29/{sub}/scored_slate.parquet"),
        (V29_LIVE_DIR / f"{sub}/per_model.npz", V29_LIVE_DIR / f"{sub}/scored_slate.parquet"),
    ]
    for npz_p, sl_p in v29_p_candidates:
        if npz_p.is_file() and sl_p.is_file():
            v29_keys = pl.read_parquet(check_unsealed(sl_p), columns=["qid", "ik14"]).with_columns(
                pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
            )
            v29_pm = _load_per_model_npz(npz_p)
            m_dict = next(iter(v29_pm.values()))
            if v29_keys.equals(keys_df):
                pm[V29_NAME] = m_dict
            else:
                tmp = v29_keys.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in m_dict.items()])
                al = keys_df.join(tmp.unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
                pm[V29_NAME] = {f: al[f].fill_null(np.nan).to_numpy() for f in m_dict}
            break
    return keys_df, pm


def _build_specuni_df_with_basin_std(
    keys_df: pl.DataFrame,
    pm: dict[str, dict[str, np.ndarray]],
    wanted_names: tuple[str, ...],
) -> pl.DataFrame:
    gids = keys_df["qid"].to_numpy()
    comb = _combine_specuni_from_per_model(pm, wanted_names, gids)
    # Compute inter-basin std strictly from the models present in wanted_names
    sub_pm = {nm: pm[nm] for nm in wanted_names if nm in pm}
    basin_sd = compute_specuni_basin_std(sub_pm, gids, field="norag")
    return (
        keys_df.select("qid", "ik14")
        .with_columns(
            pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
            pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
            pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
            pl.Series("specuni_p_absent", comb["p_absent"], dtype=pl.Float64),
            pl.Series("su_basin_std", basin_sd, dtype=pl.Float64),
        )
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("specuni_rag").max(),
            pl.col("specuni_norag").max(),
            pl.col("specuni_fwd").max(),
            pl.col("specuni_p_absent").mean(),
            pl.col("su_basin_std").mean(),
        )
    )


def _load_swapguard_specuni_v12(
    v11_cache: Path,
    v12_cache: Path,
    split: str,
    *,
    include_v29: bool,
) -> pl.DataFrame:
    sg_dir = check_unsealed(v11_cache / "su3m_sg/swapguard")
    v28_dir = check_unsealed(v11_cache / "su1m_v28/swapguard")
    v29_dir = v12_cache / "su1m_v29/swapguard"
    pq_name = "np500_table_k64.parquet" if split == "right" else "np500_table_perm_k64.parquet"
    pm_name = "per_model_table.npz" if split == "right" else "per_model_table_perm.npz"

    df = pl.read_parquet(sg_dir / pq_name).with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
    pm = _load_per_model_npz(sg_dir / pm_name)

    def _merge(d_dir: Path, force_name: str | None = None) -> None:
        if not (d_dir / pm_name).is_file():
            return
        d_df = pl.read_parquet(d_dir / pq_name, columns=["qid", "ik14"]).with_columns(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        d_pm = _load_per_model_npz(d_dir / pm_name)
        for nm, d in d_pm.items():
            dst_nm = force_name or nm
            if d_df.equals(df.select("qid", "ik14")):
                pm[dst_nm] = d
            else:
                tmp = d_df.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in d.items()])
                al = df.select("qid", "ik14").join(tmp.unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
                pm[dst_nm] = {f: al[f].fill_null(np.nan).to_numpy() for f in d}

    _merge(v28_dir)
    if include_v29:
        _merge(v29_dir, force_name=V29_NAME)
        wanted: tuple[str, ...] = ("v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v28_scratch_v26_sev2_pf3", V29_NAME)
    else:
        wanted = ("v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v28_scratch_v26_sev2_pf3")

    gids = df["qid"].to_numpy()
    comb = _combine_specuni_from_per_model(pm, wanted, gids)
    sub_pm = {nm: pm[nm] for nm in wanted if nm in pm}
    basin_sd = compute_specuni_basin_std(sub_pm, gids, field="norag")
    return df.select("qid", "ik14").with_columns(
        pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
        pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
        pl.Series("su_basin_std", basin_sd, dtype=pl.Float64),
    )


def _attach_acq_features(df: pl.DataFrame, acq_df: pl.DataFrame) -> pl.DataFrame:
    drop_c = [c for c in REGIME_ACQ_COLS if c in df.columns]
    out = df.drop(drop_c) if drop_c else df
    return out.join(acq_df, on="qid", how="left", maintain_order="left")


def _attach_fwd5_lce(df: pl.DataFrame, lce_path: Path | None) -> pl.DataFrame:
    drop_c = [c for c in ("fwd5_lce_bilat", "fwd5_stock_bilat", "fwd5_unmatched", "fwd5_explained") if c in df.columns]
    out = df.drop(drop_c) if drop_c else df
    if lce_path is None or not lce_path.is_file():
        return out
    lce = (
        pl.read_parquet(check_unsealed(lce_path))
        .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("fwd5_lce_bilat").cast(pl.Float64).max(),
            pl.col("fwd5_stock_bilat").cast(pl.Float64).max(),
            pl.col("fwd5_unmatched").cast(pl.Float64).mean(),
            pl.col("fwd5_explained").cast(pl.Float64).mean(),
        )
    )
    return out.join(lce, on=["qid", "ik14"], how="left", maintain_order="left")


def _attach_fh_su_basin(slots: pl.DataFrame, fh_path: Path, su_df: pl.DataFrame) -> pl.DataFrame:
    out = slots.drop("su_basin_std") if "su_basin_std" in slots.columns else slots
    return _attach_fh_and_specuni(out, fh_path, su_df)


def _fit_phys_for_spec(
    spec: TrackEArmSpec,
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
) -> PurePhysicsModel:
    if not spec.fit_phys:
        return PurePhysicsModel(
            engine_cols=spec.engine_cols,
            weights=spec.prior_weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=0.05,
            align_partial_coverage=True,
        )
    # Use class-balanced weights across W1 C1/C2/C3 so C3 & heavy/OOD regimes carry full representation
    cls_w = {"C1": 1.0, "C2": 1.0, "C3": 1.0}
    q_weights = {
        int(q): cls_w.get(str(c), 1.0)
        for q, c in tr_owners.select("qid", "cls").iter_rows()
    }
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
        regime_min_share=spec.regime_min_share,
        regime_delta_clip=spec.regime_delta_clip,
        fix_bias=spec.fix_bias,
    )


def _fit_arm1_for_spec(
    spec: TrackEArmSpec,
    slots: pl.DataFrame,
    truth: np.ndarray,
    owners: pl.DataFrame,
    phys: PurePhysicsModel,
    sf_weights: slotfill.Weights,
) -> Arm1WithinFormulaModel:
    if spec.arm1_mode == "v11_cf":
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
    if spec.arm1_mode == "cf_v12":
        return cf12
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
        use_r5_corr_pq_q=False,
        fit_pq_ood=False,
        cf_v12_mode=False,
    )
    return dataclasses.replace(
        cf12,
        wf_anchor_model=wf_anc.to_dict(),
        cf_blend_base=float(spec.cf_blend_base),
        cf_blend_ood=float(spec.cf_blend_ood),
    )


def _boot_slices_ext(base_rr: np.ndarray, arm_rr: np.ndarray, fam: np.ndarray, owners_df: pl.DataFrame) -> dict:
    out: dict[str, dict] = {
        "all": paired_family_bootstrap(base_rr, arm_rr, fam, draws=5000, seed=0),
    }
    if "cls" in owners_df.columns:
        cls_arr = owners_df["cls"].to_numpy()
        for c in ("C1", "C2", "C3"):
            m = cls_arr == c
            if m.any():
                out[c] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=1)
        if "pool" in owners_df.columns:
            pool_arr = owners_df["pool"].to_numpy()
            m_c3_np = (cls_arr == "C3") & (pool_arr == "np")
            m_c3_pub = (cls_arr == "C3") & (pool_arr == "pub")
            m_c3_np_pub = (cls_arr == "C3") & np.isin(pool_arr, ("np", "pub"))
            if m_c3_np.any():
                out["C3_np"] = paired_family_bootstrap(base_rr[m_c3_np], arm_rr[m_c3_np], fam[m_c3_np], draws=5000, seed=5)
            if m_c3_pub.any():
                out["C3_pub"] = paired_family_bootstrap(base_rr[m_c3_pub], arm_rr[m_c3_pub], fam[m_c3_pub], draws=5000, seed=6)
            if m_c3_np_pub.any():
                out["C3_np_pub"] = paired_family_bootstrap(
                    base_rr[m_c3_np_pub], arm_rr[m_c3_np_pub], fam[m_c3_np_pub], draws=5000, seed=7
                )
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


def _eval_standalone_phys_mrr(
    df: pl.DataFrame,
    scores: np.ndarray,
    owners: pl.DataFrame,
    truth_mask: np.ndarray,
) -> np.ndarray:
    """Per-query MRR aligned to `owners['qid']` for standalone PurePhysicsModel evaluation."""
    sub = df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)).with_columns(
        pl.Series("__t", truth_mask.astype(bool)),
        pl.Series("__sc", np.asarray(scores, dtype=np.float64)).fill_nan(None),
    )
    rk = (
        sub.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
        .filter("__t")
        .group_by("qid")
        .agg(pl.col("rk").min().alias("rk"))
    )
    al = owners.select(pl.col("qid").cast(pl.Int64)).join(rk, on="qid", how="left", maintain_order="left")
    return al.select(pl.when(pl.col("rk").is_not_null()).then(1.0 / pl.col("rk")).otherwise(0.0)).to_series().to_numpy()


def _summarize_regime_weights(phys: PurePhysicsModel, df: pl.DataFrame) -> dict:
    """Summarize learned query-level engine trust weights across physical strata."""
    W = phys.compute_regime_weights(df, group=("qid",))
    q_df = df.select(
        "qid",
        *[c for c in ("q_has_na", "q_has_neg", "q_is_dual_pol", "q_ce_absent", "q_is_stepped_ce", "q_pmz") if c in df.columns],
        *([pl.col("c1_prob").fill_null(0.0).alias("c1_prob")] if "c1_prob" in df.columns else []),
    ).with_columns([pl.Series(f"__w_{i}", W[:, i]) for i in range(len(phys.engine_cols))])
    q_agg = q_df.group_by("qid").agg(
        *[pl.col(f"__w_{i}").first() for i in range(len(phys.engine_cols))],
        *[pl.col(c).first() for c in ("q_has_na", "q_has_neg", "q_is_dual_pol", "q_ce_absent", "q_is_stepped_ce", "q_pmz") if c in q_df.columns],
        *([pl.col("c1_prob").max().alias("max_c1")] if "c1_prob" in q_df.columns else []),
    )

    def _mean_w(sub: pl.DataFrame) -> dict[str, float]:
        if sub.is_empty():
            return {}
        return {
            col: round(float(sub[f"__w_{i}"].mean()), 4)
            for i, col in enumerate(phys.engine_cols)
        }

    out: dict[str, dict] = {"all": _mean_w(q_agg)}
    if "q_has_na" in q_agg.columns:
        out["has_na"] = _mean_w(q_agg.filter(pl.col("q_has_na") > 0.5))
    if "q_has_neg" in q_agg.columns:
        out["has_neg"] = _mean_w(q_agg.filter(pl.col("q_has_neg") > 0.5))
    if "q_is_dual_pol" in q_agg.columns:
        out["dual_pol"] = _mean_w(q_agg.filter(pl.col("q_is_dual_pol") > 0.5))
    if "q_ce_absent" in q_agg.columns:
        out["ce_absent"] = _mean_w(q_agg.filter(pl.col("q_ce_absent") > 0.5))
    if "q_pmz" in q_agg.columns:
        out["pmz_lt_300"] = _mean_w(q_agg.filter(pl.col("q_pmz") < 300.0))
        out["pmz_gt_500"] = _mean_w(q_agg.filter(pl.col("q_pmz") > 500.0))
    if "max_c1" in q_agg.columns:
        out["c1_ge_080"] = _mean_w(q_agg.filter(pl.col("max_c1") >= 0.80))
    return out


def _evaluate_track_e_arm(
    spec: TrackEArmSpec,
    w1_panel: UnifiedPanel,
    w1_truth: np.ndarray,
    w1_folds: np.ndarray,
    h1_panel: UnifiedPanel,
    h1_truth: np.ndarray,
    np_panel: UnifiedPanel,
    np_truth: np.ndarray,
    np_strata: dict[str, np.ndarray],
    sg_right: pl.DataFrame,
    sg_perm: pl.DataFrame,
    sf_weights: slotfill.Weights,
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
    oof_phys_scores = np.full(w1_slots.height, np.nan, dtype=np.float64)
    oof_pi_parts: list[pl.DataFrame] = []
    fold_diag: list[dict] = []

    for f in range(5):
        tr_m = row_folds != f
        va_m = row_folds == f
        tr_q = w1_owners.filter(pl.Series(w1_folds != f))
        tr_slots = w1_slots.filter(pl.Series(tr_m))
        va_slots = w1_slots.filter(pl.Series(va_m))

        phys_f = _fit_phys_for_spec(spec, tr_slots, w1_truth[tr_m], tr_q)
        oof_phys_scores[va_m] = phys_f.score(va_slots, group=("qid",))

        a1_f = _fit_arm1_for_spec(spec, tr_slots, w1_truth[tr_m], tr_q, phys_f, sf_weights)
        m_tr, sc_tr, hm_tr, _ = a1_f.apply_to_slots(
            tr_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
        )
        m_va, sc_va, hm_va, _ = a1_f.apply_to_slots(
            va_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
        )
        if "e2e_p_absent" in m_tr.columns:
            m_tr = m_tr.drop("e2e_p_absent")
        if "e2e_p_absent" in m_va.columns:
            m_va = m_va.drop("e2e_p_absent")

        a2_f = Arm2CrossChannelInterleave.fit(
            m_tr,
            sc_tr,
            hm_tr,
            w1_truth[tr_m],
            tr_q,
            l2_pi=0.02,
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
        fold_diag.append(
            {
                "fold": f,
                "phys_base_w": [round(float(x), 4) for x in phys_f.weights],
                "w_phys": round(a1_f.w_phys, 4),
                "w_phys_q": round(a1_f.w_phys_q, 4),
                "pi_bias": round(a2_f.pi_bias, 4),
            }
        )

    oof_pi = pl.concat(oof_pi_parts).sort("qid")
    w1_issued, key_map = issue_top25_from_scores(w1_slots, oof_scores, key_map, workers=workers)
    w1_rr, _, key_map = eval_issued_rr(w1_issued, w1_owners, key_map, workers=workers)
    c3_diag = _c3_hyp_diagnostics(w1_slots, oof_scores, w1_owners, oof_pi)

    # Full-W1 fit for zero-shot H1, NP500, SwapGuard & production bundle
    full_phys = _fit_phys_for_spec(spec, w1_slots, w1_truth, w1_owners)
    full_a1 = _fit_arm1_for_spec(spec, w1_slots, w1_truth, w1_owners, full_phys, sf_weights)
    m_full, sc_full, hm_full, _ = full_a1.apply_to_slots(
        w1_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    if "e2e_p_absent" in m_full.columns:
        m_full = m_full.drop("e2e_p_absent")
    full_a2 = Arm2CrossChannelInterleave.fit(
        m_full,
        sc_full,
        hm_full,
        w1_truth,
        w1_owners,
        l2_pi=0.02,
        include_fh_hm_gap=False,
        use_post_slotfill_h1_rel=True,
        pi_feature_names=spec.arm2_feature_names,
        c3_absence_damping=spec.c3_absence_damping,
        top_k_sd=25,
        member_gap_col="__u_member",
    )
    full_bundle = UnifiedBundle(
        version=f"v12-regime-{spec.name}",
        pure_physics=full_phys,
        arm1_within_formula=full_a1,
        arm2_cross_channel=full_a2,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
    )

    # Zero-shot H1 & NP500
    m_h1, sc_h1, hm_h1, d_h1 = full_a1.apply_to_slots(
        h1_panel.slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    if "e2e_p_absent" in m_h1.columns:
        m_h1 = m_h1.drop("e2e_p_absent")
    h1_sc, h1_pi = full_a2.score(m_h1, sc_h1, hm_h1)
    h1_iss, key_map = issue_top25_from_scores(h1_panel.slots, h1_sc, key_map, workers=workers)
    h1_rr, _, key_map = eval_issued_rr(h1_iss, h1_panel.owners, key_map, workers=workers)

    m_np, sc_np, hm_np, d_np = full_a1.apply_to_slots(
        np_panel.slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    if "e2e_p_absent" in m_np.columns:
        m_np = m_np.drop("e2e_p_absent")
    np_sc, np_pi = full_a2.score(m_np, sc_np, hm_np)
    np_iss, key_map = issue_top25_from_scores(np_panel.slots, np_sc, key_map, workers=workers)
    np_rr, _, key_map = eval_issued_rr(np_iss, np_panel.owners, key_map, workers=workers)

    # SwapGuard on exact full_phys
    sg_res = _eval_swapguard(full_phys, sg_right, sg_perm)

    # Standalone PurePhysicsModel MRR diagnostics (W1 OOF, H1, NP500)
    w1_phys_rr = _eval_standalone_phys_mrr(w1_slots, oof_phys_scores, w1_owners, w1_truth)
    h1_phys_sc = full_phys.score(h1_panel.slots, group=("qid",))
    h1_phys_rr = _eval_standalone_phys_mrr(h1_panel.slots, h1_phys_sc, h1_panel.owners, h1_truth)
    np_phys_sc = full_phys.score(np_panel.slots, group=("qid",))
    np_phys_rr = _eval_standalone_phys_mrr(np_panel.slots, np_phys_sc, np_panel.owners, np_truth)

    w1_fam = w1_owners["family"].to_numpy()
    h1_fam = h1_panel.owners["family"].to_numpy()
    np_fam = np_panel.owners["family"].to_numpy()

    def _strata_boots(base_key: str) -> dict:
        return {
            k: paired_family_bootstrap(baselines["np500"][base_key][m], np_rr[m], np_fam[m], draws=5000, seed=10)
            for k, m in np_strata.items()
        }

    report = {
        "arm": spec.name,
        "desc": spec.desc,
        "specuni_tag": spec.specuni_tag,
        "use_fwd5_lce": spec.use_fwd5_lce,
        "engine_cols": list(spec.engine_cols),
        "fit_phys": spec.fit_phys,
        "regime_features": list(spec.regime_features),
        "wall_s": round(time.monotonic() - t0, 2),
        "standalone_phys": {
            "w1_oof": round(float(w1_phys_rr.mean()), 5),
            "w1_envnp": round(float(w1_phys_rr[(w1_owners["pool"] == "np").to_numpy()].mean()), 5),
            "w1_c3": round(float(w1_phys_rr[(w1_owners["cls"] == "C3").to_numpy()].mean()), 5),
            "h1": round(float(h1_phys_rr.mean()), 5),
            "np500": round(float(np_phys_rr.mean()), 5),
            "np500_na": round(float(np_phys_rr[np_strata["has_na"]].mean()), 5),
            "np500_neg": round(float(np_phys_rr[np_strata["has_negative"]].mean()), 5),
            "np500_ce0": round(float(np_phys_rr[np_strata["ce_absent"]].mean()), 5),
            "np500_ce1": round(float(np_phys_rr[np_strata["ce_present"]].mean()), 5),
        },
        "regime_weights_summary": {
            "w1": _summarize_regime_weights(full_phys, w1_slots),
            "h1": _summarize_regime_weights(full_phys, h1_panel.slots),
            "np500": _summarize_regime_weights(full_phys, np_panel.slots),
        },
        "w1_oof_vs_v8": _boot_slices_ext(baselines["w1"]["v8"], w1_rr, w1_fam, w1_owners),
        "w1_oof_vs_v11": _boot_slices_ext(baselines["w1"]["v11"], w1_rr, w1_fam, w1_owners),
        "w1_oof_vs_v12": _boot_slices_ext(baselines["w1"]["v12"], w1_rr, w1_fam, w1_owners),
        "w1_c3_diag": c3_diag,
        "h1_vs_v8": paired_family_bootstrap(baselines["h1"]["v8"], h1_rr, h1_fam, draws=5000, seed=20),
        "h1_vs_v11": paired_family_bootstrap(baselines["h1"]["v11"], h1_rr, h1_fam, draws=5000, seed=22),
        "h1_vs_v12": paired_family_bootstrap(baselines["h1"]["v12"], h1_rr, h1_fam, draws=5000, seed=23),
        "h1_diag": {**d_h1, "pi_p50": round(float(h1_pi["pi"].quantile(0.50)), 4)},
        "np500_vs_v8": paired_family_bootstrap(baselines["np500"]["v8"], np_rr, np_fam, draws=5000, seed=30),
        "np500_vs_v11": paired_family_bootstrap(baselines["np500"]["v11"], np_rr, np_fam, draws=5000, seed=32),
        "np500_vs_v12": paired_family_bootstrap(baselines["np500"]["v12"], np_rr, np_fam, draws=5000, seed=33),
        "np500_strata_vs_v11": _strata_boots("v11"),
        "np500_strata_vs_v12": _strata_boots("v12"),
        "np500_diag": {**d_np, "pi_p50": round(float(np_pi["pi"].quantile(0.50)), 4)},
        "swapguard": sg_res,
        "fold_diag": fold_diag,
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
    ap.add_argument("--v11-cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--v12-cache-dir", type=Path, default=DATA / "tmp/v12_engines_20261203")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v12_engines_20261203/regime_eval")
    ap.add_argument("--export-bundle", type=Path, default=None)
    ap.add_argument("--export-arm", type=str, default=None)
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
    v11_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v11_unify_bundle.json"))
    v12_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v12_unify_bundle.json"))

    t_all = time.monotonic()
    with Scope() as scope:
        print("[1/5] Loading exact v8-release (0.526 LB), v11-Unify, and v12_blend75 baselines...", flush=True)
        w1_panel = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_v8 = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8 = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (h1_v8, np_v8):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)

        key_map: dict[str, str] = {}
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        w1_v8_al = w1_panel.owners.select("qid").join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")
        w1_rr_v8 = w1_v8_al["candidate_rr"].to_numpy().astype(np.float64)

        h1_sc_v8, _ = score_bundle(h1_v8.slots, v8_bundle, sf_weights, arm="arm2")
        h1_iss_v8, key_map = issue_top25_from_scores(h1_v8.slots, h1_sc_v8, key_map, workers=args.workers)
        h1_rr_v8, _, key_map = eval_issued_rr(h1_iss_v8, h1_v8.owners, key_map, workers=args.workers)

        np_sc_v8, _ = score_bundle(np_v8.slots, v8_bundle, sf_weights, arm="arm2")
        np_iss_v8, key_map = issue_top25_from_scores(np_v8.slots, np_sc_v8, key_map, workers=args.workers)
        np_rr_v8, _, key_map = eval_issued_rr(np_iss_v8, np_v8.owners, key_map, workers=args.workers)

        np_strata = _load_np500_strata(np_v8.owners)
        del h1_v8, np_v8
        gc.collect()

        print("[2/5] Loading W1 K=96, H1, NP500, SwapGuard + acquisition features + v29 + Fwd5-LCE...", flush=True)
        w1_slots_v11, _ = apply_plugins(w1_panel.slots, _v11_plugins(args.v11_cache_dir, "w1"))
        w1_panel.slots = w1_slots_v11
        w1_truth, key_map = _build_truth_mask(w1_panel.slots, w1_panel.owners, key_map, args.workers)
        w1_folds = make_family_folds(w1_panel.owners["family"].to_numpy(), n_folds=5, seed=20261129)

        h1_panel = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.v11_cache_dir, "h1"))
        np_panel = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.v11_cache_dir, "np500"))

        # Truth masks for standalone PurePhysicsModel evaluation on H1 & NP500
        def _panel_truth_mask(panel: UnifiedPanel) -> np.ndarray:
            j = panel.slots.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)).join(
                panel.owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String)),
                on="qid",
                how="left",
                maintain_order="left",
            )
            return (j["ik14"] == j["truth_key"]).fill_null(False).to_numpy().astype(bool)

        h1_truth = _panel_truth_mask(h1_panel)
        np_truth = _panel_truth_mask(np_panel)

        # Query-only acquisition features (strictly candidate-permutation invariant!)
        w1_q = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"])
        h1_q = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"])
        np_q = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"])
        sgp_q = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"])

        w1_acq = extract_query_acquisition_features(w1_q, SpectrumStore(check_unsealed(DATA / "corpus/spectra_store")))
        h1_acq = extract_query_acquisition_features(h1_q, SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        np_acq = extract_query_acquisition_features(np_q, np_st)
        sgp_acq = extract_query_acquisition_features(sgp_q, np_st)

        w1_panel.slots = _attach_acq_features(w1_panel.slots, w1_acq)
        h1_panel.slots = _attach_acq_features(h1_panel.slots, h1_acq)
        np_panel.slots = _attach_acq_features(np_panel.slots, np_acq)

        # SwapGuard base tables
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r_base, sg_p_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (args.v11_cache_dir / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (args.v11_cache_dir / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r_base = _attach_acq_features(sg_r_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq)
        sg_p_base = _attach_acq_features(sg_p_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq)

        # Precompute SpecUni ensembles (5m_v28, 6m_v29, 7m_v29) with 3-basin su_basin_std
        w1_k, w1_pm = _load_per_model_with_v29(args.v11_cache_dir, args.v12_cache_dir, "w1")
        h1_k, h1_pm = _load_per_model_with_v29(args.v11_cache_dir, args.v12_cache_dir, "h1")
        np_k, np_pm = _load_per_model_with_v29(args.v11_cache_dir, args.v12_cache_dir, "np500")
        print(f"  Loaded per-model SpecUni keys: W1={sorted(w1_pm.keys())}, H1={len(h1_pm)}, NP500={len(np_pm)}", flush=True)

        su_by_tag: dict[str, dict[str, pl.DataFrame]] = {}
        for tag, names, inc_v29 in (
            ("5m_v28", SEV2_5M_V28_NAMES, False),
            ("6m_v29", SEV2_6M_V29_SWAP_NAMES, True),
            ("7m_v29", SEV2_7M_V29_NAMES, True),
        ):
            su_by_tag[tag] = {
                "w1": _build_specuni_df_with_basin_std(w1_k, w1_pm, names),
                "h1": _build_specuni_df_with_basin_std(h1_k, h1_pm, names),
                "np500": _build_specuni_df_with_basin_std(np_k, np_pm, names),
                "sg_r": _load_swapguard_specuni_v12(args.v11_cache_dir, args.v12_cache_dir, "right", include_v29=inc_v29),
                "sg_p": _load_swapguard_specuni_v12(args.v11_cache_dir, args.v12_cache_dir, "perm", include_v29=inc_v29),
            }
        del w1_pm, h1_pm, np_pm
        gc.collect()

        def _set_engine_state(specuni_tag: str, use_fwd5_lce: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
            su = su_by_tag[specuni_tag]
            w1_panel.slots = _attach_fh_su_basin(w1_panel.slots, args.v11_cache_dir / "fh_w1.parquet", su["w1"])
            h1_panel.slots = _attach_fh_su_basin(h1_panel.slots, args.v11_cache_dir / "fh_h1.parquet", su["h1"])
            np_panel.slots = _attach_fh_su_basin(np_panel.slots, args.v11_cache_dir / "fh_np500.parquet", su["np500"])
            w1_panel.slots = _attach_fwd5_lce(w1_panel.slots, args.v12_cache_dir / "fwd5_lce_w1_k96.parquet" if use_fwd5_lce else None)
            h1_panel.slots = _attach_fwd5_lce(h1_panel.slots, args.v12_cache_dir / "fwd5_lce_h1.parquet" if use_fwd5_lce else None)
            np_panel.slots = _attach_fwd5_lce(np_panel.slots, args.v12_cache_dir / "fwd5_lce_np500.parquet" if use_fwd5_lce else None)

            sg_r = sg_r_base.join(su["sg_r"], on=["qid", "ik14"], how="left", maintain_order="left")
            sg_p = sg_p_base.join(su["sg_p"], on=["qid", "ik14"], how="left", maintain_order="left")
            sg_r = _attach_fwd5_lce(sg_r, args.v12_cache_dir / "fwd5_lce_sg_right.parquet" if use_fwd5_lce else None)
            sg_p = _attach_fwd5_lce(sg_p, args.v12_cache_dir / "fwd5_lce_sg_perm.parquet" if use_fwd5_lce else None)
            return sg_r, sg_p

        print("[3/5] Establishing exact v11-Unify and v12_blend75 baselines (5-fold W1 OOF + committed bundles)...", flush=True)
        sg_r_cur, sg_p_cur = _set_engine_state("5m_v28", False)
        cur_state = ("5m_v28", False)

        # Exact committed bundle parity on H1/NP500
        h1_sc_v11_b, _ = score_bundle(h1_panel.slots.drop("e2e_p_absent"), v11_bundle, sf_weights, arm="arm2")
        h1_iss_v11_b, key_map = issue_top25_from_scores(h1_panel.slots, h1_sc_v11_b, key_map, workers=args.workers)
        h1_rr_v11_b, _, key_map = eval_issued_rr(h1_iss_v11_b, h1_panel.owners, key_map, workers=args.workers)

        np_sc_v11_b, _ = score_bundle(np_panel.slots.drop("e2e_p_absent"), v11_bundle, sf_weights, arm="arm2")
        np_iss_v11_b, key_map = issue_top25_from_scores(np_panel.slots, np_sc_v11_b, key_map, workers=args.workers)
        np_rr_v11_b, _, key_map = eval_issued_rr(np_iss_v11_b, np_panel.owners, key_map, workers=args.workers)

        h1_sc_v12_b, _ = score_bundle(h1_panel.slots.drop("e2e_p_absent"), v12_bundle, sf_weights, arm="arm2")
        h1_iss_v12_b, key_map = issue_top25_from_scores(h1_panel.slots, h1_sc_v12_b, key_map, workers=args.workers)
        h1_rr_v12_b, _, key_map = eval_issued_rr(h1_iss_v12_b, h1_panel.owners, key_map, workers=args.workers)

        np_sc_v12_b, _ = score_bundle(np_panel.slots.drop("e2e_p_absent"), v12_bundle, sf_weights, arm="arm2")
        np_iss_v12_b, key_map = issue_top25_from_scores(np_panel.slots, np_sc_v12_b, key_map, workers=args.workers)
        np_rr_v12_b, _, key_map = eval_issued_rr(np_iss_v12_b, np_panel.owners, key_map, workers=args.workers)

        baselines: dict[str, dict[str, np.ndarray]] = {
            "w1": {"v8": w1_rr_v8, "v11": w1_rr_v8, "v12": w1_rr_v8},
            "h1": {"v8": h1_rr_v8, "v11": h1_rr_v11_b, "v12": h1_rr_v12_b},
            "np500": {"v8": np_rr_v8, "v11": np_rr_v11_b, "v12": np_rr_v12_b},
        }

        v11_ref_spec = TrackEArmSpec(
            name="v11_unify_ref",
            desc="Incumbent v11-Unify (5m_v28 + fwd5_ppm + static 4-eng)",
            specuni_tag="5m_v28",
            use_fwd5_lce=False,
            arm1_mode="v11_cf",
            arm2_feature_names=ARM2_V11_HYB_CF,
            c3_absence_damping=0.90,
        )
        v11_rep, v11_rrs, key_map = _evaluate_track_e_arm(
            v11_ref_spec, w1_panel, w1_truth, w1_folds, h1_panel, h1_truth, np_panel, np_truth,
            np_strata, sg_r_cur, sg_p_cur, sf_weights, baselines, key_map, args.workers,
        )
        baselines["w1"]["v11"] = v11_rrs["w1"]
        baselines["h1"]["v11"] = v11_rrs["h1"]
        baselines["np500"]["v11"] = v11_rrs["np500"]

        v12_ref_spec = TrackEArmSpec(
            name="v12_blend75_ref",
            desc="Incumbent v12_blend75 (5m_v28 + fwd5_ppm + static 4-eng)",
            specuni_tag="5m_v28",
            use_fwd5_lce=False,
            arm1_mode="blend_wf11_cf12",
            cf_blend_base=0.75,
            cf_blend_ood=0.25,
            arm2_feature_names=ARM2_V12_INCG_1C,
            c3_absence_damping=0.85,
        )
        v12_rep, v12_rrs, key_map = _evaluate_track_e_arm(
            v12_ref_spec, w1_panel, w1_truth, w1_folds, h1_panel, h1_truth, np_panel, np_truth,
            np_strata, sg_r_cur, sg_p_cur, sf_weights, baselines, key_map, args.workers,
        )
        baselines["w1"]["v12"] = v12_rrs["w1"]
        baselines["h1"]["v12"] = v12_rrs["h1"]
        baselines["np500"]["v12"] = v12_rrs["np500"]
        print(
            f"  v11 parity: W1={v11_rrs['w1'].mean():.5f} H1={v11_rrs['h1'].mean():.5f}({h1_rr_v11_b.mean():.5f}) "
            f"NP500={v11_rrs['np500'].mean():.5f}({np_rr_v11_b.mean():.5f})\n"
            f"  v12 parity: W1={v12_rrs['w1'].mean():.5f} H1={v12_rrs['h1'].mean():.5f}({h1_rr_v12_b.mean():.5f}) "
            f"NP500={v12_rrs['np500'].mean():.5f}({np_rr_v12_b.mean():.5f})",
            flush=True,
        )

        # Cleanly ordered experimental arms (grouped by engine state to avoid redundant reloads!)
        arms: list[TrackEArmSpec] = [
            # --- BLOCK 1: Regime gating on OLD v11 engines (isolates pure gating vs v12_blend75!) ---
            TrackEArmSpec(
                name="reg_v11eng_core_5eng",
                desc="Pure RegimeTrust (Acq+SelfDiag 5-eng) on OLD v11 engines (5m_v28 + fwd5_ppm)",
                specuni_tag="5m_v28",
                use_fwd5_lce=False,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_bias=0.25,
                l2_regime=0.50,
            ),
            # --- BLOCK 2: Engine-only ablation (Fwd5-LCE alone, v29 6m alone, v29 7m alone — ALL static!) ---
            TrackEArmSpec(
                name="eng_fwd5_lce_static",
                desc="Engine upgrade: +Forward-v5 Anchored Latent-CE ONLY (5m_v28, static 4-eng)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
            ),
            TrackEArmSpec(
                name="eng_v29_6m_static",
                desc="Engine upgrade: +SpecUni v29 6m swap (-d10x3) ONLY (fwd5_ppm, static 4-eng)",
                specuni_tag="6m_v29",
                use_fwd5_lce=False,
            ),
            TrackEArmSpec(
                name="eng_v29_7m_static",
                desc="Engine upgrade: +SpecUni v29 7m (SEv2-5m+v28+v29) ONLY (fwd5_ppm, static 4-eng)",
                specuni_tag="7m_v29",
                use_fwd5_lce=False,
            ),
            # --- BLOCK 3: Combined fresh engines (6m_v29 + Fwd5-LCE): static vs learned-static (B=0) vs RegimeTrust ---
            TrackEArmSpec(
                name="eng_6m_v29_lce_static",
                desc="Combined fresh engines (6m_v29 swap + Fwd5-LCE), STATIC [0.25,0.25,0.10,0.40]",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
            ),
            TrackEArmSpec(
                name="eng_6m_v29_lce_fitstatic5",
                desc="Control: 6m_v29 + Fwd5-LCE with LEARNED STATIC 5-eng weights (B=0, no regime gating)",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=(),
                l2_bias=0.25,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_acq_5eng",
                desc="RegimeTrust (Acquisition-ONLY 6 feats, 5-eng) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_ACQ_ONLY,
                l2_bias=0.25,
                l2_regime=0.50,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_selfdiag_5eng",
                desc="RegimeTrust (Self-Diagnostics-ONLY 5 feats, 5-eng) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_bias=0.25,
                l2_regime=0.50,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_full_5eng",
                desc="RegimeTrust (Full Acq+SelfDiag 10 feats, 5-eng, L2=0.50) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_bias=0.25,
                l2_regime=0.50,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_full_5eng_reg15",
                desc="RegimeTrust (Full Acq+SelfDiag 10 feats, 5-eng, strong L2=1.50) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_bias=0.50,
                l2_regime=1.50,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_full_4eng",
                desc="RegimeTrust (Full Acq+SelfDiag 10 feats, 4-eng fwd_v11_family) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_bias=0.25,
                l2_regime=0.50,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_fixbias_5eng",
                desc="RegimeTrust (Full Acq+SelfDiag, fix_bias=True around SwapGuard anchor) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_regime=0.50,
                fix_bias=True,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_cons_5eng",
                desc="RegimeTrust (Full Acq+SelfDiag + Unsupervised Cross-Family Agree, 5-eng) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CONSENSUS,
                l2_bias=0.25,
                l2_regime=0.75,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_peaks_5eng",
                desc="RegimeTrust (Full Acq+SelfDiag + log_n_peaks + fwd5_lce_shift, 5-eng) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_PEAKS,
                l2_bias=0.25,
                l2_regime=0.75,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_full_5eng_cf12",
                desc="RegimeTrust (Full Acq+SelfDiag 5-eng) inside standalone cf_v12 Arm1 on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_bias=0.25,
                l2_regime=0.50,
                arm1_mode="cf_v12",
            ),
            # --- BLOCK 4: 7-model SpecUni (SEv2-5m + v28 + v29) + Fwd5-LCE ---
            TrackEArmSpec(
                name="eng_7m_v29_lce_static",
                desc="Combined fresh engines (7m_v29 + Fwd5-LCE), STATIC [0.25,0.25,0.10,0.40]",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
            ),
            TrackEArmSpec(
                name="reg_7m_lce_full_5eng",
                desc="RegimeTrust (Full Acq+SelfDiag 10 feats, 5-eng) on 7m_v29 + Fwd5-LCE",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_bias=0.25,
                l2_regime=0.50,
            ),
            TrackEArmSpec(
                name="reg_7m_lce_fixbias_5eng",
                desc="RegimeTrust (Full Acq+SelfDiag, fix_bias=True) on 7m_v29 + Fwd5-LCE",
                specuni_tag="7m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_CORE,
                l2_regime=0.50,
                fix_bias=True,
            ),
            # --- BLOCK 5: Unshrunk RegimeTrust (proper mean-NLL L2 scale 0.02..0.10 + separated RAG spans + 5m_v28+LCE) ---
            TrackEArmSpec(
                name="reg_5m_lce_selfdiag_5eng_l005",
                desc="RegimeTrust (SelfDiag 5-eng, L2=0.05) on 5m_v28 + Fwd5-LCE (zero v29 NP500 dip)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_bias=0.20,
                l2_regime=0.05,
                regime_delta_clip=2.0,
            ),
            TrackEArmSpec(
                name="reg_5m_lce_fullsep_5eng_l005",
                desc="RegimeTrust (FullSep 11 feats, 5-eng, L2=0.05) on 5m_v28 + Fwd5-LCE",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_bias=0.20,
                l2_regime=0.05,
                regime_delta_clip=2.0,
            ),
            TrackEArmSpec(
                name="reg_5m_lce_fullsep_4eng_l005",
                desc="RegimeTrust (FullSep 11 feats, 4-eng, L2=0.05) on 5m_v28 + Fwd5-LCE",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_bias=0.20,
                l2_regime=0.05,
                regime_delta_clip=2.0,
            ),
            TrackEArmSpec(
                name="reg_5m_lce_fitstatic5",
                desc="Control: 5m_v28 + Fwd5-LCE with LEARNED STATIC 5-eng weights (B=0)",
                specuni_tag="5m_v28",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=(),
                l2_bias=0.20,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_selfdiag_5eng_l005",
                desc="RegimeTrust (SelfDiag 5-eng, L2=0.05) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_bias=0.20,
                l2_regime=0.05,
                regime_delta_clip=2.0,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_selfdiag_5eng_l002",
                desc="RegimeTrust (SelfDiag 5-eng, L2=0.02) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_SELFDIAG_ONLY,
                l2_bias=0.15,
                l2_regime=0.02,
                regime_delta_clip=2.2,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_fullsep_5eng_l005",
                desc="RegimeTrust (FullSep 11 feats, 5-eng, L2=0.05) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_bias=0.20,
                l2_regime=0.05,
                regime_delta_clip=2.0,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_fullsep_5eng_l002",
                desc="RegimeTrust (FullSep 11 feats, 5-eng, L2=0.02) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_bias=0.15,
                l2_regime=0.02,
                regime_delta_clip=2.2,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_fullsep_4eng_l005",
                desc="RegimeTrust (FullSep 11 feats, 4-eng, L2=0.05) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_4,
                prior_weights=WEIGHTS_4,
                fit_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_bias=0.20,
                l2_regime=0.05,
                regime_delta_clip=2.0,
            ),
            TrackEArmSpec(
                name="reg_6m_lce_fullsep_fixb_l005",
                desc="RegimeTrust (FullSep 11 feats, 5-eng, fix_bias=True, L2=0.05) on 6m_v29 + Fwd5-LCE",
                specuni_tag="6m_v29",
                use_fwd5_lce=True,
                engine_cols=ENGINES_5,
                prior_weights=WEIGHTS_5,
                fit_phys=True,
                regime_features=REGIME_FULL_SEP,
                l2_regime=0.05,
                fix_bias=True,
                regime_delta_clip=2.0,
            ),
        ]

        if args.arms:
            wanted = {a.strip() for a in args.arms.split(",") if a.strip()}
            arms = [a for a in arms if a.name in wanted]
            if not arms:
                raise ValueError(f"No matching arms for --arms={args.arms!r}")

        print(f"[4/5] Evaluating {len(arms)} Track E arms (5-fold W1 OOF + Zero-Shot H1/NP500/SwapGuard)...", flush=True)
        all_reports: dict[str, dict] = {"v11_unify_ref": v11_rep, "v12_blend75_ref": v12_rep}

        for spec in arms:
            st_key = (spec.specuni_tag, spec.use_fwd5_lce)
            if st_key != cur_state:
                sg_r_cur, sg_p_cur = _set_engine_state(*st_key)
                cur_state = st_key
                gc.collect()

            rep, _, key_map = _evaluate_track_e_arm(
                spec, w1_panel, w1_truth, w1_folds, h1_panel, h1_truth, np_panel, np_truth,
                np_strata, sg_r_cur, sg_p_cur, sf_weights, baselines, key_map, args.workers,
            )
            all_reports[spec.name] = rep
            w1v12 = rep["w1_oof_vs_v12"]
            w1v11 = rep["w1_oof_vs_v11"]
            sg = rep["swapguard"]
            sp = rep["standalone_phys"]
            print(
                f"  [{spec.name:26s}] W1={w1v12['all']['arm']:.5f}(vs12 {w1v12['all']['delta']:+.5f}, vs11 {w1v11['all']['delta']:+.5f}) "
                f"Disj={w1v12['disjoint']['arm']:.5f} EnvNP={w1v12['envnp']['arm']:.5f}({w1v12['envnp']['delta']:+.5f}) "
                f"C1={w1v12['C1']['arm']:.5f} C2={w1v12['C2']['arm']:.5f} C3={w1v12['C3']['arm']:.5f} "
                f"BW={w1v12['board_weighted']['arm']:.5f} | "
                f"H1={_fmt_boot(rep['h1_vs_v12'])} | NP500={_fmt_boot(rep['np500_vs_v12'])} "
                f"[Na]={rep['np500_strata_vs_v12']['has_na']['arm']:.5f} Neg={rep['np500_strata_vs_v12']['has_negative']['arm']:.5f} "
                f"CE0={rep['np500_strata_vs_v12']['ce_absent']['arm']:.5f} | "
                f"Phys(W1/H1/NP)={sp['w1_oof']:.4f}/{sp['h1']:.4f}/{sp['np500']:.4f} | "
                f"SG={sg['right_mrr']:.5f}/{sg['perm_mrr']:.5f}/{sg['median_rho']:.4f} {'PASS' if sg['gate_pass'] else 'FAIL'}",
                flush=True,
            )

        summary = {
            "wall_s": round(time.monotonic() - t_all, 2),
            "usage": scope.report(),
            "baselines": {
                "w1_v8": round(float(w1_rr_v8.mean()), 5),
                "w1_v11": round(float(baselines["w1"]["v11"].mean()), 5),
                "w1_v12": round(float(baselines["w1"]["v12"].mean()), 5),
                "h1_v8": round(float(h1_rr_v8.mean()), 5),
                "h1_v11": round(float(baselines["h1"]["v11"].mean()), 5),
                "h1_v12": round(float(baselines["h1"]["v12"].mean()), 5),
                "np500_v8": round(float(np_rr_v8.mean()), 5),
                "np500_v11": round(float(baselines["np500"]["v11"].mean()), 5),
                "np500_v12": round(float(baselines["np500"]["v12"].mean()), 5),
            },
            "arms": all_reports,
        }
        out_json = args.out_dir / "track_e_regime_trust_report.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
        if args.export_bundle is not None:
            exp_name = args.export_arm or next(k for k in all_reports if k not in ("v11_unify_ref", "v12_blend75_ref"))
            if exp_name not in all_reports:
                raise KeyError(f"--export-arm {exp_name!r} not in evaluated arms: {list(all_reports)}")
            save_artifact(args.export_bundle, all_reports[exp_name]["full_bundle"])
            print(f"[5/5] Exported winning bundle ({exp_name}) to {args.export_bundle}", flush=True)
        print(f"[5/5] Saved Track E report to {out_json} in {summary['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
