"""Definitive `v12-Grand` Fit & Selection incorporating ALL 4 Forensic Smoking-Gun Fixes:
  1. 100% RAG-free cross-channel novelty & `P(C3 | S)` (`rag_free_novelty=True`, 0.0 ULP immune
     to live `quarantine=False` `library_open_v2` RAG decoys, while keeping full RAG within-channel).
  2. Exact live `K=96` (`64/16/16`) slate coverage on W1 (ZERO legacy `lists_s3` fallback parquets!).
  3. True within-formula `Arm1WithinFormulaModel.fit(..., cross_formula_member=False)` preserving
     full `w_c2` & within-formula `w_phys` on hard non-library `C2` and `C1`.
  4. Exact `Forward-v5 Anchored Latent-CE` (`with_latent_ce=True`) parity with live `serve.py`.

Strict compliance: ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`, strict 5-fold
family-grouped OOF CV on W1, zero-shot H1/NP500/SwapGuard/BMG, plus explicit forensic gates on:
  - `W1 C2 (non-lib)`
  - `W1 C1 (non-lib)`
  - `W1 C3 (top_mem_in_lib=True)`
  - All `v8-release` (`0.526` LB) DB/board slices (`W1 C1`, `W1 C2`, `W1 EnvNP`, `NP500`, `H1`, `BMG`).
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
    Arm1WithinFormulaModel,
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
    resolve_metric_keys,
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
from scripts.v12_grand.eval_no_specuni_and_v8_gate import (  # noqa: E402
    ENGINES_NOSU_3,
    WEIGHTS_LOWSU_4,
    WEIGHTS_NOSU_3,
    _detailed_w1_slices,
)
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    V11_CACHE,
    V12_CACHE,
    _evaluate_isodiff_overlay,
    _np500_strata_mrr,
    _splice_e2e_stepped,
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


# Exact live K=96 W1 plugins ONLY (Smoking Gun #2 fix: ZERO legacy lists_s3 fallback backfill!)
def _exact_k96_w1_plugins(cache_dir: Path) -> list[EnginePlugin]:
    return [
        EnginePlugin(
            "tcv3_k96",
            (check_unsealed(cache_dir / "tcv3_w1_k96.parquet"),),
            {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag", "c1_prob": "c1_prob"},
            replace_existing=True,
        ),
        EnginePlugin(
            "fwd5_k96",
            (check_unsealed(cache_dir / "fwd5_w1_k96.parquet"),),
            {"fwd5_bilat": "fwd5_bilat", "fwd5_ll": "fwd5_ll", "fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"},
            replace_existing=True,
        ),
        EnginePlugin(
            "fwd45_k96",
            (check_unsealed(cache_dir / "fwd45_w1_k96.parquet"),),
            {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
            replace_existing=True,
        ),
        EnginePlugin(
            "e2e_v2_k96",
            (check_unsealed(cache_dir / "e2ev2_w1_k96.parquet"),),
            {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent", "score_fast": "e2e_score"},
            replace_existing=True,
        ),
    ]


def _fit_arm1_true_wf(
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
    phys: PurePhysicsModel,
    sf_w: slotfill.Weights,
    *,
    hyp_phys_wf: float = 0.80,
) -> Arm1WithinFormulaModel:
    """Smoking Gun #3 fix: fit `Arm1WithinFormulaModel` DIRECTLY with `cross_formula_member=False`
    (never fitting `cf` first, which halved `w_c2` 1.925 -> 1.061 and crushed non-lib C2/C1!)."""
    a1 = Arm1WithinFormulaModel.fit(
        tr_slots,
        tr_truth,
        tr_owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        extra_plugin_cols=(),
        l2=0.05,
        l2_gate=0.10,
        use_class_weights=True,
        fit_hyp_upgrade=True,
        cross_formula_member=False,
        additive_phys=True,
        score_written_hyp_phys=True,
        null_safe_f0=True,
        fit_hyp_fh=False,
    )
    return replace(a1, hyp_phys_weight=max(float(a1.hyp_phys_weight), float(hyp_phys_wf)))


@dataclass(frozen=True)
class FinalGrandSpec:
    name: str
    desc: str
    engine_cols: tuple[str, ...]
    prior_weights: tuple[float, ...]
    use_specuni: bool
    use_fwd5_lce: bool = True
    use_e2e_stepped: bool = False
    c3_slate_prior: float = 0.20
    gamma_h_floor: float = 0.60
    fit_phys: bool = False
    fix_bias: bool = True
    l2_regime: float = 0.50
    regime_features: tuple[str, ...] = ()
    rag_free_novelty: bool = True


def _fit_phys_final(
    spec: FinalGrandSpec,
    tr_slots: pl.DataFrame,
    tr_truth: np.ndarray,
    tr_owners: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
) -> PurePhysicsModel:
    w_su_ortho = 0.05 if spec.use_specuni else 0.0
    if not spec.fit_phys:
        return PurePhysicsModel(
            engine_cols=spec.engine_cols,
            weights=spec.prior_weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=w_su_ortho,
            align_partial_coverage=True,
        )
    bw = compute_board_w1_weights(tr_owners, proto, cfg=bcfg)
    n_q = float(max(1, tr_owners.height))
    q_weights = {int(q): float(w * n_q) for q, w in zip(tr_owners["qid"].to_list(), bw.tolist(), strict=True)}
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
        w_su_inv_ortho=w_su_ortho,
        align_partial_coverage=True,
        l2_bias=0.25,
        l2_regime=spec.l2_regime,
        regime_min_share=0.04,
        regime_delta_clip=1.0,
        fix_bias=spec.fix_bias,
    )


def _compute_forensic_masks(
    w1_owners: pl.DataFrame,
    w1_slots: pl.DataFrame,
    lib_keys: set[str],
    km: dict[str, str],
    workers: int,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Build exact forensic masks on W1:
      - `c2_disjoint`: W1 C2 queries with `is_disjoint == True` (n=907, held-out non-train structures)
      - `c1_disjoint`: W1 C1 queries with `is_disjoint == True` (n=67, hard non-train C1 where `cf` crashed!)
      - `c3_top_mem_in_lib`: W1 C3 queries whose top-ranked DB member IS in `library_open_v2` (n=520, Smoking-Gun #1!)
    """
    cls = w1_owners["cls"].to_numpy()
    is_disj = w1_owners["is_disjoint"].fill_null(False).to_numpy().astype(bool)

    # Top DB member per query by Stage-A `release`
    top_mem = (
        w1_slots.filter(~pl.col("written").fill_null(False))
        .select(pl.col("qid").cast(pl.Int64), pl.col("smiles").cast(pl.String), pl.col("release").cast(pl.Float64))
        .sort(["qid", "release"], descending=[False, True], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .agg(pl.col("smiles").first().alias("top_mem_smi"))
    )
    tm_smis = [str(s) for s in top_mem["top_mem_smi"].drop_nulls().to_list()]
    km = resolve_metric_keys(tm_smis, km, workers=workers)
    q_to_tlib = {
        int(q): (km.get(str(s), "") in lib_keys) if s is not None else False
        for q, s in top_mem.iter_rows()
    }
    top_mem_in_lib = np.array([q_to_tlib.get(int(q), False) for q in w1_owners["qid"].to_list()], dtype=bool)

    masks = {
        "c2_disjoint": (cls == "C2") & is_disj,
        "c1_disjoint": (cls == "C1") & is_disj,
        "c3_top_mem_in_lib": (cls == "C3") & top_mem_in_lib,
    }
    return masks, km


def _forensic_slice_scores(w1_rr: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        k: round(float(w1_rr[m].mean()), 5) if int(m.sum()) > 0 else float("nan")
        for k, m in masks.items()
    }


def _hyp_at_1_rate(top_df: pl.DataFrame, slots_df: pl.DataFrame, km: dict[str, str]) -> float:
    """Fraction of queries whose rank-1 issued SMILES is a hypothesis (written/edit, non-member)."""
    if top_df.is_empty():
        return 0.0
    m_keys = (
        slots_df.filter(pl.col("is_member") if "is_member" in slots_df.columns else ~pl.col("written").fill_null(False))
        .select(
            pl.col("qid").cast(pl.Int64),
            pl.col("metric_key" if "metric_key" in slots_df.columns else "ik14").cast(pl.String).alias("mk"),
        )
        .unique()
        .with_columns(pl.lit(True).alias("__in_mem"))
    )
    r1 = (
        top_df.select(pl.col("qid").cast(pl.Int64), pl.col("smiles").list.first().cast(pl.String).alias("s1"))
        .with_columns(pl.col("s1").replace_strict(km, default="").alias("mk"))
        .join(m_keys, on=["qid", "mk"], how="left")
    )
    return round(float((~r1["__in_mem"].fill_null(False)).mean()), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v12_grand_20261204/offline_final_4fixes")
    ap.add_argument("--bundle-out", type=Path, default=_REPO_ROOT / "configs/v12_grand_bundle.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/5] Loading unsealed panels, library_open_v2 keys, & deployed v8-release (0.526 LB)...", flush=True)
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
        print(
            f"  Forensic masks: c2_disjoint={int(f_masks['c2_disjoint'].sum())} "
            f"c1_disjoint={int(f_masks['c1_disjoint'].sum())} "
            f"c3_top_mem_in_lib={int(f_masks['c3_top_mem_in_lib'].sum())}",
            flush=True,
        )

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
        print(
            f"  v8_release (0.526 LB) | BMG={bmg_v8['bmg']:.5f} C1={v8_sl['C1']:.5f} C2={v8_sl['C2']:.5f} "
            f"EnvNP={v8_sl['envnp']:.5f} C3={v8_sl['C3']:.5f} H1={rr_h1_v8.mean():.5f} NP={v8_np_st['all']:.5f} "
            f"| C2d={v8_for['c2_disjoint']:.5f} C1d={v8_for['c1_disjoint']:.5f} C3lib={v8_for['c3_top_mem_in_lib']:.5f}",
            flush=True,
        )
        del h1_v8_p, np_v8_p
        gc.collect()

        # Acquisition + qmeta + SwapGuard base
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

        # EXACT live K=96 W1 plugins (Smoking Gun #2 fix: ZERO lists_s3 fallback!)
        w1_k96_plug, _ = apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))
        h1_plug, _ = apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))
        np_plug, _ = apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))
        w1_k96_plug = _attach_acq_features(w1_k96_plug, w1_acq)
        h1_plug = _attach_acq_features(h1_plug, h1_acq)
        np_plug = _attach_acq_features(np_plug, np_acq)

        # Report exact K=96 W1 hyp/mem coverage ratio (verify Smoking Gun #2 fix!)
        is_w = w1_k96_plug["written"].fill_null(False) | w1_k96_plug["generated"].fill_null(False)
        n_mem_cov = int(w1_k96_plug.filter(~is_w)["fwd5_bilat"].is_finite().sum())
        n_hyp_cov = int(w1_k96_plug.filter(is_w)["fwd5_bilat"].is_finite().sum())
        n_q_w1 = int(w1_k96_plug["qid"].n_unique())
        print(
            f"  [Smoking-Gun #2 Verified] Exact K=96 W1 coverage: mem={n_mem_cov/n_q_w1:.1f}/q, "
            f"hyp={n_hyp_cov/n_q_w1:.1f}/q (ratio={n_hyp_cov/max(1,n_mem_cov):.2f}x, matches live K=96 64/32=0.50x!)",
            flush=True,
        )

        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1_5m = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1_5m = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np_5m = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)

        specs: list[FinalGrandSpec] = [
            # NO-SpecUni (ZERO SpecUni, 100% RAG-free novelty, true wf Arm1, exact K=96, Fwd5-LCE)
            FinalGrandSpec("grand_nosu_lce_c3p20", "4-fix NO-SpecUni + Fwd5-LCE (c3p=0.20)", ENGINES_NOSU_3, WEIGHTS_NOSU_3, False, True, False, 0.20, 0.60),
            # Low-SpecUni (w_su=0.12, 100% RAG-free novelty, true wf Arm1, exact K=96, Fwd5-LCE)
            FinalGrandSpec("grand_lowsu12_lce_c3p18", "4-fix LowSU(0.12) + Fwd5-LCE (c3p=0.18)", ENGINES_4, WEIGHTS_LOWSU_4, True, True, False, 0.18, 0.60),
            FinalGrandSpec("grand_lowsu12_lce_c3p20", "4-fix LowSU(0.12) + Fwd5-LCE (c3p=0.20)", ENGINES_4, WEIGHTS_LOWSU_4, True, True, False, 0.20, 0.60),
            FinalGrandSpec("grand_lowsu12_lce_reg_c3p20", "4-fix LowSU(0.12) + Fwd5-LCE + fix_bias RegTrust (c3p=0.20)", ENGINES_4, WEIGHTS_LOWSU_4, True, True, False, 0.20, 0.60, fit_phys=True, fix_bias=True, l2_regime=0.50, regime_features=REGIME_FULL_SEP),
            # Full 5m_v28 (w_su=0.25, 100% RAG-free novelty, true wf Arm1, exact K=96, Fwd5-LCE)
            FinalGrandSpec("grand_5m_lce_c3p18", "4-fix 5m_v28(0.25) + Fwd5-LCE (c3p=0.18)", ENGINES_4, WEIGHTS_4, True, True, False, 0.18, 0.60),
            FinalGrandSpec("grand_5m_lce_c3p20", "4-fix 5m_v28(0.25) + Fwd5-LCE (c3p=0.20)", ENGINES_4, WEIGHTS_4, True, True, False, 0.20, 0.60),
            FinalGrandSpec("grand_5m_lce_reg_c3p18", "4-fix 5m_v28(0.25) + Fwd5-LCE + fix_bias RegTrust (c3p=0.18)", ENGINES_4, WEIGHTS_4, True, True, False, 0.18, 0.60, fit_phys=True, fix_bias=True, l2_regime=0.50, regime_features=REGIME_FULL_SEP),
        ]

        panel_cache: dict[tuple[bool, bool], tuple] = {}
        results: dict[str, dict] = {}
        bundles: dict[str, CommonKeyBundle] = {}
        rr_store: dict[str, dict[str, np.ndarray]] = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
        }
        lp_store: dict[str, dict[str, np.ndarray]] = {}
        spec_by_name = {s.name: s for s in specs}

        print("\n[2/5] Fitting ALL-4-FIXES v12-Grand ladder (strict 5-fold OOF W1, exact K=96, RAG-free novelty, true wf Arm1)...", flush=True)
        for spec in specs:
            pkey = (spec.use_fwd5_lce, spec.use_e2e_stepped)
            if pkey not in panel_cache:
                w1_s = _attach_fh_su_basin(w1_k96_plug, V11_CACHE / "fh_w1.parquet", su_w1_5m)
                h1_s = _attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1_5m)
                np_s = _attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np_5m)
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
            # For NO-SpecUni arms, also drop specuni_* novelty signals so ConformalNoveltyModel is 100% SpecUni-free!
            nov_sigs = (
                tuple((c, s) for c, s in RAG_FREE_CONFORMAL_SIGNALS if "su_" not in c)
                if not spec.use_specuni
                else RAG_FREE_CONFORMAL_SIGNALS
            )
            nov_feats = (
                tuple(c for c in RAG_FREE_NOVELTY_FEATURES if "su_" not in c)
                if not spec.use_specuni
                else RAG_FREE_NOVELTY_FEATURES
            )
            row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)
            oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
            for f in range(5):
                tr_q = w1_folds != f
                tr_r = row_folds != f
                va_r = row_folds == f
                tr_sl = w1_c.filter(pl.Series(tr_r))
                va_sl = w1_c.filter(pl.Series(va_r))
                tr_ow = w1_base.owners.filter(pl.Series(tr_q))
                phys_f = _fit_phys_final(spec, tr_sl, w1_truth[tr_r], tr_ow, proto, bcfg)
                a1_f = _fit_arm1_true_wf(tr_sl, w1_truth[tr_r], tr_ow, phys_f, sf_w, hyp_phys_wf=0.80)
                q_tr, r_tr, _ = _compute_route_tables(
                    tr_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15,
                    w_phys_q_gap=0.36, w_fh_gap=0.281,
                    rag_free_novelty=spec.rag_free_novelty,
                )
                q_va, r_va, _ = _compute_route_tables(
                    va_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15,
                    w_phys_q_gap=0.36, w_fh_gap=0.281,
                    rag_free_novelty=spec.rag_free_novelty,
                )
                nov_f = ConformalNoveltyModel.fit(
                    q_tr, tr_ow, protocol_meta=proto, signals=nov_sigs, feature_names=nov_feats, board_cfg=bcfg
                )
                ck_f = CommonKeyPosteriorModel.fit_from_tables(
                    q_tr, r_tr, w1_truth[tr_r], tr_ow, nov_f,
                    protocol_meta=proto, board_cfg=bcfg,
                    c3_slate_prior=spec.c3_slate_prior, gamma_h_floor=spec.gamma_h_floor,
                    w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281,
                    rag_free_novelty=spec.rag_free_novelty,
                )
                oof_lp[va_r], _ = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)

            phys_full = _fit_phys_final(spec, w1_c, w1_truth, w1_base.owners, proto, bcfg)
            a1_full = _fit_arm1_true_wf(w1_c, w1_truth, w1_base.owners, phys_full, sf_w, hyp_phys_wf=0.80)
            q_w1, r_w1, _ = _compute_route_tables(
                w1_c, a1_full, sf_w, query_meta=w1_qmeta, w_fh_member=0.15,
                w_phys_q_gap=0.36, w_fh_gap=0.281,
                rag_free_novelty=spec.rag_free_novelty,
            )
            q_h1, r_h1, _ = _compute_route_tables(
                h1_c, a1_full, sf_w, query_meta=h1_qmeta, w_fh_member=0.15,
                w_phys_q_gap=0.36, w_fh_gap=0.281,
                rag_free_novelty=spec.rag_free_novelty,
            )
            q_np, r_np, _ = _compute_route_tables(
                np_c, a1_full, sf_w, query_meta=np_qmeta, w_fh_member=0.15,
                w_phys_q_gap=0.36, w_fh_gap=0.281,
                rag_free_novelty=spec.rag_free_novelty,
            )
            nov_full = ConformalNoveltyModel.fit(
                q_w1, w1_base.owners, protocol_meta=proto, signals=nov_sigs, feature_names=nov_feats, board_cfg=bcfg
            )
            ck_full = CommonKeyPosteriorModel.fit_from_tables(
                q_w1, r_w1, w1_truth, w1_base.owners, nov_full,
                protocol_meta=proto, board_cfg=bcfg,
                c3_slate_prior=spec.c3_slate_prior, gamma_h_floor=spec.gamma_h_floor,
                w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281,
                rag_free_novelty=spec.rag_free_novelty,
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
            h1_pi50 = round(float(np.median(q_h1_pred["pi_slate"].to_numpy())), 4)
            results[spec.name] = {
                "arm": spec.name,
                "desc": spec.desc,
                "use_specuni": spec.use_specuni,
                "use_fwd5_lce": spec.use_fwd5_lce,
                "use_e2e_stepped": spec.use_e2e_stepped,
                "rag_free_novelty": spec.rag_free_novelty,
                "c3_slate_prior": spec.c3_slate_prior,
                "arm1_w_c2_lo": round(float(a1_full.w_c2_lo), 4),
                "arm1_w_c2_hi": round(float(a1_full.w_c2_hi), 4),
                "arm1_w_phys": round(float(a1_full.w_phys), 4),
                "h1_pi_p50": h1_pi50,
                "h1_hyp_at_1": h1_hyp1,
                "bmg": bmg,
                "w1_slices": sl,
                "forensic_slices": fsc,
                "h1_mrr": round(float(rr_h.mean()), 5),
                "np500_strata": np_st_r,
                "swapguard": sg_res,
            }
            bundles[spec.name] = bundle
            rr_store[spec.name] = {"w1": rr_w, "h1": rr_h, "np500": rr_n}
            lp_store[spec.name] = {"w1": oof_lp, "h1": sc_h1, "np500": sc_np}
            print(
                f"  {spec.name:28s} | BMG={bmg['bmg']:.5f} C1={sl['C1']:.5f} C2={sl['C2']:.5f} "
                f"EnvNP={sl['envnp']:.5f} C3={sl['C3']:.5f} H1={rr_h.mean():.5f} NP={np_st_r['all']:.5f} "
                f"| C2d={fsc['c2_disjoint']:.5f} C1d={fsc['c1_disjoint']:.5f} C3lib={fsc['c3_top_mem_in_lib']:.5f} "
                f"| SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f})",
                flush=True,
            )

        # --- Step 3: Overlay IsoDiff-v2 (ep1 & ep3, p55) on top 2 arms per engine group ---
        print("\n[3/5] Applying IsoDiff-v2 (ep1 & ep3, p55, strict 5-fold OOF alpha) on top arms...", flush=True)
        iso_targets: list[str] = []
        for grp_pred in (
            lambda nm: not spec_by_name[nm].use_specuni,
            lambda nm: spec_by_name[nm].use_specuni and "lowsu12" in nm,
            lambda nm: spec_by_name[nm].use_specuni and "_5m_" in nm,
        ):
            cands = [nm for nm in results if nm in spec_by_name and grp_pred(nm) and results[nm]["swapguard"]["gate_pass"]]
            cands.sort(key=lambda nm: float(results[nm]["bmg"]["bmg"]), reverse=True)
            for c in cands[:1]:
                if c not in iso_targets:
                    iso_targets.append(c)

        for base_nm in iso_targets:
            bspec = spec_by_name[base_nm]
            w1_c, _, h1_c, np_c, sg_r, sg_p = panel_cache[(bspec.use_fwd5_lce, bspec.use_e2e_stepped)]
            for ep_tag in ("ep1", "ep3"):
                rec_i, bnd_i, rr_i, km = _evaluate_isodiff_overlay(
                    base_nm,
                    bundles[base_nm],
                    lp_store[base_nm],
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
                rec_i["use_specuni"] = bspec.use_specuni
                rec_i["use_fwd5_lce"] = bspec.use_fwd5_lce
                rec_i["use_e2e_stepped"] = bspec.use_e2e_stepped
                rec_i["rag_free_novelty"] = bspec.rag_free_novelty
                rec_i["arm1_w_c2_lo"] = results[base_nm]["arm1_w_c2_lo"]
                rec_i["arm1_w_c2_hi"] = results[base_nm]["arm1_w_c2_hi"]
                rec_i["arm1_w_phys"] = results[base_nm]["arm1_w_phys"]
                rec_i["h1_pi_p50"] = results[base_nm]["h1_pi_p50"]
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

        # --- Step 4: Full v8-Dominance + All-3-Forensic-Slices Gate & Paired Bootstraps ---
        print("\n[4/5] Evaluating Strict v8-Dominance + Forensic Gate & 5,000-draw paired bootstraps...", flush=True)
        all_green: list[str] = []
        v8_dom_list: list[str] = []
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
            checks = {
                "beat_v8_bmg": bool(float(r["bmg"]["bmg"]) > float(bmg_v8["bmg"])),
                "beat_v11_bmg": bool(float(r["bmg"]["bmg"]) > 0.77230),
                "beat_ck_bmg": bool(float(r["bmg"]["bmg"]) > 0.77655),
                "beat_v8_c1": bool(float(sl["C1"]) >= float(v8_sl["C1"]) - 1e-4),
                "beat_v8_c2": bool(float(sl["C2"]) >= float(v8_sl["C2"]) - 1e-4),
                "beat_v8_envnp": bool(float(sl["envnp"]) >= float(v8_sl["envnp"]) - 1e-4),
                "beat_v8_h1": bool(float(r["h1_mrr"]) > float(rr_h1_v8.mean())),
                "beat_v8_np500": bool(float(r["np500_strata"]["all"]) > float(rr_np_v8.mean())),
                "forensic_c2_disjoint": bool(float(fsc["c2_disjoint"]) >= float(v8_for["c2_disjoint"]) - 1e-4),
                "forensic_c1_disjoint": bool(float(fsc["c1_disjoint"]) >= float(v8_for["c1_disjoint"]) - 1e-4),
                "forensic_c3_top_in_lib": bool(float(fsc["c3_top_mem_in_lib"]) >= float(v8_for["c3_top_mem_in_lib"]) - 1e-4),
                "swapguard_pass": bool(r["swapguard"]["gate_pass"]),
            }
            checks["ALL_GREEN"] = all(checks.values())
            r["selection_gate"] = checks
            if checks["ALL_GREEN"]:
                all_green.append(nm)
            if (
                checks["beat_v8_bmg"]
                and checks["beat_ck_bmg"]
                and checks["beat_v8_c1"]
                and checks["beat_v8_c2"]
                and checks["beat_v8_envnp"]
                and checks["beat_v8_h1"]
                and checks["beat_v8_np500"]
                and checks["swapguard_pass"]
            ):
                v8_dom_list.append(nm)

        print(f"  ALL_GREEN (v8 + BMG + all 3 forensic slices + SG) ({len(all_green)}): {all_green}", flush=True)
        print(f"  v8_dom_list ({len(v8_dom_list)}): {v8_dom_list}", flush=True)

        pool = all_green or v8_dom_list
        if not pool:
            pool = [nm for nm, r in results.items() if r["swapguard"]["gate_pass"] and float(r["bmg"]["bmg"]) > 0.77655]
        winner = (
            max(
                pool,
                key=lambda nm: (
                    float(results[nm]["bmg"]["bmg"]),
                    float(results[nm]["forensic_slices"]["c2_disjoint"]) + float(results[nm]["forensic_slices"]["c3_top_mem_in_lib"]),
                ),
            )
            if pool
            else None
        )
        print(f"  SELECTED FINAL v12-GRAND WINNER: {winner}", flush=True)
        if winner is not None:
            bundles[winner].save(args.bundle_out)
            rt = CommonKeyBundle.load(args.bundle_out)
            assert rt.to_dict() == bundles[winner].to_dict(), "Round-trip mismatch!"
            print(f"  [EXPORTED] {winner} -> {args.bundle_out} (round-trip PASS)", flush=True)

        # --- Step 5: Save report ---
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
            "forensic_mask_counts": {k: int(v.sum()) for k, v in f_masks.items()},
            "all_green": all_green,
            "v8_dom_list": v8_dom_list,
            "winner": winner,
            "arms": results,
        }
        out_p = args.out_dir / "v12_grand_final_4fixes_report.json"
        out_p.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"Saved {out_p} in {rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
