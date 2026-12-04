"""Diagnostic suite for Breakthrough #1:
  1. Board-Matched Evaluation Gate + Retrodiction Test (v7-fix 0.518, v8-release 0.526, v10.6 0.492, v11-Unify, v11 delta=-8).
  2. Exact Deduplicated v11 Issuance Oracles (frozen within-channel interleaving vs free reordering of unique metric_keys).
  3. Absolute Spectral-Fit Novelty Evidence (Claude B2): conformal p-value & residualized AUC on W1 C3(np+pub) vs C2, H1, NP500.

ZERO H2 access (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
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
    check_retrodiction,
    compute_bmg_scalar,
    evaluate_board_matched_gate,
    load_w1_protocol_meta,
)
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    resolve_metric_keys,
)
from casmi.v10_native.serve import (  # noqa: E402
    OrthogonalPhysicsConfig,
    V10NativeDecisionParams,
    combine_specuni_ensemble,
    fuse_orthogonal_physics_consensus,
    select_v10_native_slate,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    V8_E0_DIR,
    _attach_fh_and_specuni,
    _build_truth_mask,
    _load_specuni_panel_df,
    _v8_e0_plugins,
    _v11_plugins,
)

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
OUT_DIR = DATA / "tmp/v12_commonkey_20261203"


def _replay_v106_exact(
    w1_base,
    h1_base,
    np_base,
    key_map: dict[str, str],
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """Faithfully replay v10.6 Clean-Fusion (0.492 LB: 3eng_bal_20_15_20, member_qid_renorm, w_s2=1.0, pi_bias=-2.40)."""
    import importlib.util

    cal_path = check_unsealed(DATA / "tmp/v106_clean_fusion_20261203/calibrate_v106_unsealed.py")
    spec = importlib.util.spec_from_file_location("calibrate_v106_unsealed", cal_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ALT4_MODELS = mod.ALT4_MODELS
    RC2_DIR = mod.RC2_DIR
    V105_DIR = mod.V105_DIR
    _load_per_model_npz = mod._load_per_model_npz
    allocate_v106_candidate = mod.allocate_v106_candidate

    params = V10NativeDecisionParams()
    ocfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.15, w_fwd40=0.20)

    def _run_h1_np(panel, slate_p: Path, pm_p: Path, ortho_p: Path) -> np.ndarray:
        slate = pl.read_parquet(check_unsealed(slate_p)).with_columns(pl.col("qid").cast(pl.Int64))
        ortho = pl.read_parquet(check_unsealed(ortho_p))
        pm = _load_per_model_npz(pm_p)
        su_rag, su_nr, su_fwd, su_pabs = combine_specuni_ensemble(
            [pm[m]["rag"] for m in ALT4_MODELS],
            [pm[m]["norag"] for m in ALT4_MODELS],
            [pm[m]["fwd"] for m in ALT4_MODELS],
            [pm[m]["p_absent"] for m in ALT4_MODELS],
            slate["qid"].to_numpy(),
            mode="global_sd",
        )
        s2_map = panel.slots.select(pl.col("qid").cast(pl.Int64), "ik14", pl.col("s2").cast(pl.Float64)).unique(
            ["qid", "ik14"], keep="first"
        )
        full = (
            slate.with_columns(
                pl.Series("specuni_rag", su_rag, dtype=pl.Float64),
                pl.Series("specuni_norag", su_nr, dtype=pl.Float64),
                pl.Series("specuni_fwd", su_fwd, dtype=pl.Float64),
                pl.Series("specuni_p_absent", su_pabs, dtype=pl.Float64),
                ortho["phys_e2e_tta"],
                ortho["phys_tc_tta_norag"],
                ortho["phys_fwd40_bilat"],
            )
            .join(s2_map, on=["qid", "ik14"], how="left", maintain_order="left")
        )
        km_loc = dict(full.select("smiles", "metric_key").unique().iter_rows())
        key_map.update({k: v for k, v in km_loc.items() if k and v and not str(v).startswith("~")})
        fused, _ = fuse_orthogonal_physics_consensus(full, ocfg)
        t25, _ = allocate_v106_candidate(fused, params, w_s2=1.00, s2_mode="member_qid_renorm", key_map=km_loc, workers=workers)
        rr, _, _ = eval_issued_rr(t25, panel.owners, km_loc, workers=workers)
        return rr

    h1_rr_v106 = _run_h1_np(
        h1_base,
        RC2_DIR / "h1/scored_slate.parquet",
        RC2_DIR / "h1/per_model.npz",
        V105_DIR / "h1/h1_cap16_ortho_scores.parquet",
    )
    np_rr_v106 = _run_h1_np(
        np_base,
        RC2_DIR / "np500/scored_slate.parquet",
        RC2_DIR / "np500/per_model.npz",
        V105_DIR / "np500/np500_ortho_scores.parquet",
    )

    # W1 v10.6 replay: exact k=96 (80/8/8) + v10.6 member_qid_renorm w_s2=1.00, pi_bias=-2.40
    # Use full-coverage v11 SpecUni/ortho cache (or archived v10 cache if present) so written rows are NOT NaN-imputed!
    w1_slots = w1_base.slots.with_columns(pl.col("qid").cast(pl.Int64))
    w1_slate, km_w1 = select_v10_native_slate(
        w1_slots, k=96, k_member=80, k_written=8, k_edit=8, key_map=key_map, workers=workers, keep_s2=True
    )
    key_map.update(km_w1)
    # Attach archived specuni_rag/p_absent (from w1_slots which already has su7m_w1_k96!)
    su_cols = [c for c in ("specuni_rag", "specuni_p_absent") if c in w1_slots.columns]
    w1_slate = w1_slate.join(
        w1_slots.select("qid", "ik14", *su_cols).unique(["qid", "ik14"], keep="first"),
        on=["qid", "ik14"],
        how="left",
        maintain_order="left",
    ).with_columns(
        pl.col("specuni_rag").fill_null(pl.col("specuni_rag").min().over("qid") - 1.0).fill_null(0.0),
        pl.col("specuni_p_absent").fill_null(pl.col("specuni_p_absent").mean().over("qid")).fill_null(0.5),
    )
    t25_w1, _ = allocate_v106_candidate(
        w1_slate, params, w_s2=1.00, s2_mode="member_qid_renorm", key_map=key_map, workers=workers
    )
    w1_rr_v106, _, key_map = eval_issued_rr(t25_w1, w1_base.owners, key_map, workers=workers)
    return w1_rr_v106, h1_rr_v106, np_rr_v106, key_map


def _compute_dedup_oracles(
    slots: pl.DataFrame,
    owners: pl.DataFrame,
    arm1_scores: np.ndarray,
    hyp_m: np.ndarray,
    arm2_scores: np.ndarray,
    q_pi: pl.DataFrame,
    key_map: dict[str, str],
    workers: int,
) -> tuple[dict, dict[str, str]]:
    """Compute exact deduplicated (1 row per unique metric_key) v11 oracles & channel-swap stats."""
    # Resolve metric_key for ALL rows in top-128 per channel + any truth candidates
    # First resolve all unique smiles in slots (fast via casmi.cache)
    all_sm = slots["smiles"].drop_nulls().unique().to_list()
    key_map = resolve_metric_keys(all_sm, key_map, workers=workers)

    df = slots.select(
        "qid",
        "ik14",
        "smiles",
        "member",
        "written",
        "generated",
        "hyp",
        "release",
        pl.col("specuni_rag").is_finite().fill_null(False).alias("has_phys"),
    ).with_columns(
        mk=pl.col("smiles").replace_strict(key_map, default=""),
        arm1=pl.Series(np.asarray(arm1_scores, dtype=np.float64)).fill_nan(None),
        hyp_m=pl.Series(np.asarray(hyp_m, dtype=np.float64)).fill_nan(None),
        arm2=pl.Series(np.asarray(arm2_scores, dtype=np.float64)).fill_nan(None),
    )

    # Route overlap statistics (unique metric_keys appearing in multiple routes)
    n_rows = df.height
    n_uniq_qmk = df.filter(pl.col("mk") != "").select("qid", "mk").n_unique()
    route_agg = (
        df.filter(pl.col("mk") != "")
        .group_by("qid", "mk")
        .agg(
            n_rows=pl.len(),
            has_mem=(pl.col("member") & ~pl.col("written")).any(),
            has_edit=(~pl.col("member") & ~pl.col("written")).any(),
            has_writ=pl.col("written").any(),
            has_phys=pl.col("has_phys").any(),
        )
    )
    n_dup_keys = int((route_agg["n_rows"] > 1).sum())
    n_mem_and_hyp = int((route_agg["has_mem"] & (route_agg["has_edit"] | route_agg["has_writ"])).sum())
    n_edit_and_writ = int((route_agg["has_edit"] & route_agg["has_writ"]).sum())

    # Deduplicated within-member order (exact v11 Arm1 order: arm1 DESC, ik14 ASC)
    m_dedup = (
        df.filter(~pl.col("hyp") & (pl.col("mk") != ""))
        .sort(["qid", "arm1", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(["qid", "mk"], keep="first", maintain_order=True)
        .with_columns(r_m=pl.int_range(1, pl.len() + 1).over("qid"))
    )
    # Deduplicated within-hyp order (exact v11 Arm1b order: hyp_m DESC, release DESC, ik14 ASC)
    h_dedup = (
        df.filter(pl.col("hyp") & (pl.col("mk") != ""))
        .sort(["qid", "hyp_m", "release", "ik14"], descending=[False, True, True, False], nulls_last=True)
        .unique(["qid", "mk"], keep="first", maintain_order=True)
        .with_columns(r_h=pl.int_range(1, pl.len() + 1).over("qid"))
    )
    # Actual v11 issued order via production issue_top25_from_scores
    iss_actual, key_map = issue_top25_from_scores(slots, arm2_scores, key_map, k=25, workers=workers)
    rr_actual, rk_actual, key_map = eval_issued_rr(iss_actual, owners, key_map, k=25, workers=workers)

    # Check truth ranks in member, hyp, phys-scored slate, and full slots
    own_t = owners.select("qid", "truth_key")
    m_truth = own_t.join(m_dedup.select("qid", pl.col("mk").alias("truth_key"), "r_m"), on=["qid", "truth_key"], how="left")
    h_truth = own_t.join(h_dedup.select("qid", pl.col("mk").alias("truth_key"), "r_h"), on=["qid", "truth_key"], how="left")
    phys_truth = own_t.join(
        route_agg.filter("has_phys").select("qid", pl.col("mk").alias("truth_key")).with_columns(in_phys=pl.lit(True)),
        on=["qid", "truth_key"],
        how="left",
    )
    any_truth = own_t.join(
        route_agg.select("qid", pl.col("mk").alias("truth_key")).with_columns(in_any=pl.lit(True)),
        on=["qid", "truth_key"],
        how="left",
    )

    r_m = m_truth["r_m"].fill_null(0).to_numpy().astype(np.int32)
    r_h = h_truth["r_h"].fill_null(0).to_numpy().astype(np.int32)
    in_phys = phys_truth["in_phys"].fill_null(False).to_numpy().astype(bool)
    in_any = any_truth["in_any"].fill_null(False).to_numpy().astype(bool)

    rr_m_only = np.where((r_m >= 1) & (r_m <= 25), 1.0 / np.maximum(r_m, 1), 0.0)
    rr_h_only = np.where((r_h >= 1) & (r_h <= 25), 1.0 / np.maximum(r_h, 1), 0.0)
    # Exact Oracle A: optimal query-wise interleaving of the two frozen deduplicated streams!
    rr_oracle_interleave = np.maximum(rr_m_only, rr_h_only)
    rr_oracle_free_phys = in_phys.astype(np.float64)
    rr_oracle_free_all = in_any.astype(np.float64)

    # pi > 0.5 fraction & channel-swap loss
    pi_j = owners.select("qid").join(q_pi, on="qid", how="left", maintain_order="left")
    pi_arr = pi_j["pi"].fill_null(0.0).to_numpy()
    # Did hyp steal rank 1?
    top1_row = (
        df.filter(pl.col("mk") != "")
        .sort(["qid", "arm2", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid")
        .agg(top1_hyp=pl.col("hyp").first())
    )
    t1_j = owners.select("qid").join(top1_row, on="qid", how="left", maintain_order="left")
    top1_hyp = t1_j["top1_hyp"].fill_null(False).to_numpy().astype(bool)

    def _slice_stats(mask: np.ndarray) -> dict:
        if not mask.any():
            return {}
        return {
            "n": int(mask.sum()),
            "actual": round(float(rr_actual[mask].mean()), 5),
            "member_only": round(float(rr_m_only[mask].mean()), 5),
            "hyp_only": round(float(rr_h_only[mask].mean()), 5),
            "oracle_interleave": round(float(rr_oracle_interleave[mask].mean()), 5),
            "interleave_gap": round(float((rr_oracle_interleave[mask] - rr_actual[mask]).mean()), 5),
            "oracle_free_phys": round(float(rr_oracle_free_phys[mask].mean()), 5),
            "oracle_free_all": round(float(rr_oracle_free_all[mask].mean()), 5),
            "within_channel_gap_all": round(float((rr_oracle_free_all[mask] - rr_oracle_interleave[mask]).mean()), 5),
            "pi_gt_50": round(float((pi_arr[mask] > 0.5).mean()), 4),
            "top1_hyp_rate": round(float(top1_hyp[mask].mean()), 4),
            "member_r1_stolen_by_hyp": round(float(((r_m[mask] == 1) & top1_hyp[mask]).mean()), 4),
            "hyp_r1_stolen_by_mem": round(float(((r_h[mask] == 1) & (~top1_hyp[mask])).mean()), 4),
        }

    slices = {"all": _slice_stats(np.ones(owners.height, dtype=bool))}
    if "cls" in owners.columns:
        cls_a = owners["cls"].to_numpy()
        for c in ("C1", "C2", "C3"):
            m = cls_a == c
            if m.any():
                slices[c] = _slice_stats(m)
    if "pool" in owners.columns:
        pool_a = owners["pool"].to_numpy()
        cls_a = owners["cls"].to_numpy()
        slices["envnp"] = _slice_stats(pool_a == "np")
        slices["C3_np"] = _slice_stats((cls_a == "C3") & (pool_a == "np"))
        slices["C3_pub"] = _slice_stats((cls_a == "C3") & (pool_a == "pub"))
        slices["C3_nppub"] = _slice_stats((cls_a == "C3") & (pool_a != "e180"))
        slices["C3_e180"] = _slice_stats((cls_a == "C3") & (pool_a == "e180"))

    return {
        "dedup_stats": {
            "total_rows": n_rows,
            "unique_qid_mkey": n_uniq_qmk,
            "dup_mkey_groups": n_dup_keys,
            "keys_in_both_mem_and_hyp": n_mem_and_hyp,
            "keys_in_both_edit_and_writ": n_edit_and_writ,
        },
        "slices": slices,
    }, key_map


def _extract_query_meta_h1_np(q_path: Path, st_path: Path) -> pl.DataFrame:
    qdf = pl.read_parquet(check_unsealed(q_path)).with_columns(pl.col("qid").cast(pl.Int64))
    st = SpectrumStore(check_unsealed(st_path))
    pmz = st.meta["precursor_mz"].to_numpy().astype(np.float64)
    npk = np.diff(st.peak_off).astype(np.float64)
    rows = []
    for qid, sps in qdf.select("qid", "spectra").iter_rows():
        arr_m = pmz[sps]
        arr_p = npk[sps]
        rows.append((int(qid), float(np.median(arr_m)), float(np.median(arr_p)), int(len(sps))))
    return pl.DataFrame(rows, schema=["qid", "query_mass", "median_peaks", "scans"], orient="row")


def _extract_best_member_novelty_table(
    slots: pl.DataFrame,
    q_meta: pl.DataFrame,
    fwd5_extra_path: Path | None = None,
    ana_extra_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute per-query best-DB-member absolute spectral-fit features + library-analog density."""
    work = slots
    if fwd5_extra_path is not None and fwd5_extra_path.is_file():
        f5x = (
            pl.read_parquet(check_unsealed(fwd5_extra_path))
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .unique(["qid", "ik14"], keep="first")
        )
        keep_f5 = [c for c in ("mean_explained", "mean_unmatched", "smooth_log_m") if c in f5x.columns and c not in work.columns]
        if keep_f5:
            work = work.join(f5x.select("qid", "ik14", *keep_f5), on=["qid", "ik14"], how="left", maintain_order="left")
    if ana_extra_df is not None:
        keep_a = [c for c in ("ana_s1", "ana_tan") if c in ana_extra_df.columns and c not in work.columns]
        if keep_a:
            work = work.join(
                ana_extra_df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), *keep_a).unique(
                    ["qid", "ik14"], keep="first"
                ),
                on=["qid", "ik14"],
                how="left",
                maintain_order="left",
            )

    mem = work.filter(pl.col("member") & ~pl.col("written"))
    # Add derived RAG lift features
    exprs = []
    if "specuni_rag" in mem.columns and "specuni_norag" in mem.columns:
        exprs.append((pl.col("specuni_rag") - pl.col("specuni_norag")).alias("su_rag_lift"))
    if "tc_v3_rag" in mem.columns and "tc_v3_norag" in mem.columns:
        exprs.append((pl.col("tc_v3_rag") - pl.col("tc_v3_norag")).alias("tc_rag_lift"))
    if exprs:
        mem = mem.with_columns(exprs)

    aggs = [
        pl.len().alias("n_members"),
        pl.col("formula").n_unique().alias("n_formulas"),
    ]
    for col, alias in (
        ("fwd5_ll", "best_fwd5_ll"),
        ("fwd5_bilat", "best_fwd5_bilat"),
        ("mean_explained", "best_fwd5_expl"),
        ("smooth_log_m", "best_fwd5_slm"),
        ("specuni_norag", "best_su_norag"),
        ("specuni_rag", "best_su_rag"),
        ("specuni_fwd", "best_su_fwd"),
        ("su_rag_lift", "best_su_rag_lift"),
        ("tc_v3_norag", "best_tc_norag"),
        ("tc_v3_rag", "best_tc_rag"),
        ("tc_rag_lift", "best_tc_rag_lift"),
        ("e2e_score", "best_e2e"),
        ("c1_prob", "best_c1_prob"),
        ("s2", "best_s2"),
        ("q", "best_q"),
        ("pmi", "best_pmi"),
        ("ana_s1", "best_ana_s1"),
        ("ana_tan", "best_ana_tan"),
        ("fh_prob", "best_fh_prob"),
    ):
        if col in mem.columns:
            aggs.append(
                pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None).max().alias(alias)
            )
    if "mean_unmatched" in mem.columns:
        aggs.append(
            pl.when(pl.col("mean_unmatched").is_finite())
            .then(pl.col("mean_unmatched").cast(pl.Float64))
            .otherwise(None)
            .min()
            .alias("min_fwd5_unm")
        )
    # Also top1-by-specuni_norag member's explained intensity & fwd5_ll (matched to top candidate rather than separate max!)
    if "specuni_norag" in mem.columns:
        mem_s = mem.sort(["qid", "specuni_norag"], descending=[False, True], nulls_last=True)
        for col, alias in (
            ("fwd5_ll", "topsu_fwd5_ll"),
            ("mean_explained", "topsu_fwd5_expl"),
            ("su_rag_lift", "topsu_su_rag_lift"),
        ):
            if col in mem_s.columns:
                aggs.append(
                    pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None).first().alias(alias)
                )
        q_df = mem_s.group_by("qid").agg(aggs)
    else:
        q_df = mem.group_by("qid").agg(aggs)

    q_df = q_df.join(q_meta, on="qid", how="left", maintain_order="left").sort("qid")
    return q_df


def _audit_absolute_novelty(
    w1_nov: pl.DataFrame,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    h1_nov: pl.DataFrame,
    np_nov: pl.DataFrame,
) -> dict:
    """Audit raw and conformal-calibrated absolute spectral-fit novelty features (Claude B2)."""
    w1_j = w1_owners.select("qid", "pool", "cls").with_columns(pl.Series("fold", w1_folds)).join(
        w1_nov, on="qid", how="left", maintain_order="left"
    )
    # Context features for conformal calibration (strictly acquisition/query-level, zero labels!)
    def _ctx_mat(df: pl.DataFrame) -> np.ndarray:
        qm = np.log(np.clip(df["query_mass"].fill_null(350.0).to_numpy().astype(np.float64), 50.0, 2000.0))
        pk = np.log1p(np.clip(df["median_peaks"].fill_null(40.0).to_numpy().astype(np.float64), 1.0, 2000.0))
        sc = np.log1p(np.clip(df["scans"].fill_null(3.0).to_numpy().astype(np.float64), 1.0, 50.0))
        nm = np.log1p(np.clip(df["n_members"].fill_null(64.0).to_numpy().astype(np.float64), 1.0, 2000.0))
        nf = np.log1p(np.clip(df["n_formulas"].fill_null(5.0).to_numpy().astype(np.float64), 1.0, 500.0))
        return np.column_stack([np.ones(len(qm)), qm, pk, sc, nm, nf])

    X_w1 = _ctx_mat(w1_j)
    X_h1 = _ctx_mat(h1_nov)
    X_np = _ctx_mat(np_nov)

    # Evaluate each candidate absolute-fit signal (lower fit = more novel => negate for C3 novelty AUC!)
    cand_cols = [
        ("best_fwd5_ll", -1.0),
        ("best_fwd5_bilat", -1.0),
        ("best_fwd5_expl", -1.0),
        ("min_fwd5_unm", +1.0),
        ("best_su_norag", -1.0),
        ("best_su_rag", -1.0),
        ("best_su_fwd", -1.0),
        ("best_su_rag_lift", -1.0),
        ("best_tc_norag", -1.0),
        ("best_tc_rag", -1.0),
        ("best_tc_rag_lift", -1.0),
        ("best_e2e", -1.0),
        ("best_s2", -1.0),
        ("best_pmi", -1.0),
        ("best_ana_s1", -1.0),
        ("best_fh_prob", -1.0),
    ]

    is_c2_nppub = ((w1_j["cls"] == "C2") & (w1_j["pool"] != "e180")).to_numpy()
    is_c3_nppub = ((w1_j["cls"] == "C3") & (w1_j["pool"] != "e180")).to_numpy()
    is_c2_np = ((w1_j["cls"] == "C2") & (w1_j["pool"] == "np")).to_numpy()
    is_c3_np = ((w1_j["cls"] == "C3") & (w1_j["pool"] == "np")).to_numpy()
    folds = w1_j["fold"].to_numpy()

    def _safe_auc(pos: np.ndarray, neg: np.ndarray) -> float:
        p = pos[np.isfinite(pos)]
        n = neg[np.isfinite(neg)]
        if len(p) < 5 or len(n) < 5:
            return float("nan")
        y = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
        s = np.concatenate([p, n])
        return round(float(roc_auc_score(y, s)), 4)

    results: dict[str, dict] = {}
    for col, sign in cand_cols:
        if col not in w1_j.columns or col not in h1_nov.columns or col not in np_nov.columns:
            continue
        yw = w1_j[col].cast(pl.Float64).fill_nan(None).to_numpy()
        yh = h1_nov[col].cast(pl.Float64).fill_nan(None).to_numpy()
        yn = np_nov[col].cast(pl.Float64).fill_nan(None).to_numpy()

        # Raw novelty score = sign * y
        rw = sign * yw
        rh = sign * yh
        rn = sign * yn

        # Conformal-calibrated residualized novelty score (fit ridge on C2 np+pub hits OOF on W1, full on H1/NP500)
        conf_w = np.full_like(yw, np.nan)
        for f in range(5):
            tr = is_c2_nppub & (folds != f) & np.isfinite(yw)
            va = folds == f
            if int(tr.sum()) < 20:
                continue
            Xt = X_w1[tr]
            yt = yw[tr]
            reg = np.eye(Xt.shape[1]) * 1e-2
            reg[0, 0] = 0.0
            beta = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ yt)
            resid_tr = sign * (yt - Xt @ beta)
            sd_tr = max(float(np.std(resid_tr)), 1e-6)
            resid_va = sign * (yw[va] - X_w1[va] @ beta)
            conf_w[va] = resid_va / sd_tr

        # Full C2 np+pub conformal fit for H1 & NP500
        tr_all = is_c2_nppub & np.isfinite(yw)
        Xt = X_w1[tr_all]
        yt = yw[tr_all]
        reg = np.eye(Xt.shape[1]) * 1e-2
        reg[0, 0] = 0.0
        beta_all = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ yt)
        resid_all = sign * (yt - Xt @ beta_all)
        sd_all = max(float(np.std(resid_all)), 1e-6)
        conf_h = sign * (yh - X_h1 @ beta_all) / sd_all
        conf_n = sign * (yn - X_np @ beta_all) / sd_all

        # Conformal p-value: empirical tail prob P(C2_resid >= obs_resid) (small = anomalous/novel -> 1 - p = novelty!)
        sorted_tr = np.sort(resid_all / sd_all)

        def _conf_novelty(z: np.ndarray, _sorted: np.ndarray = sorted_tr) -> np.ndarray:
            idx = np.searchsorted(_sorted, z, side="right")
            return np.where(np.isfinite(z), idx / (len(_sorted) + 1.0), np.nan)

        results[col] = {
            "raw_auc_c3_vs_c2_nppub": _safe_auc(rw[is_c3_nppub], rw[is_c2_nppub]),
            "raw_auc_c3_vs_c2_np": _safe_auc(rw[is_c3_np], rw[is_c2_np]),
            "raw_auc_c3_vs_h1": _safe_auc(rw[is_c3_nppub], rh),
            "raw_auc_c3_vs_np500": _safe_auc(rw[is_c3_nppub], rn),
            "conf_auc_c3_vs_c2_nppub": _safe_auc(conf_w[is_c3_nppub], conf_w[is_c2_nppub]),
            "conf_auc_c3_vs_c2_np": _safe_auc(conf_w[is_c3_np], conf_w[is_c2_np]),
            "conf_auc_c3_vs_h1": _safe_auc(conf_w[is_c3_nppub], conf_h),
            "conf_auc_c3_vs_np500": _safe_auc(conf_w[is_c3_nppub], conf_n),
            "h1_conf_z_median": round(float(np.nanmedian(conf_h)), 3),
            "c2_conf_z_median": round(float(np.nanmedian(conf_w[is_c2_nppub])), 3),
            "c3_conf_z_median": round(float(np.nanmedian(conf_w[is_c3_nppub])), 3),
            "np500_conf_z_median": round(float(np.nanmedian(conf_n)), 3),
            "h1_conf_p_lt10": round(float(np.nanmean(_conf_novelty(conf_h) > 0.90)), 3),
            "c3_conf_p_lt10": round(float(np.nanmean(_conf_novelty(conf_w[is_c3_nppub]) > 0.90)), 3),
        }
    return results


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = 4
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
    v11_bundle = load_bundle(check_unsealed(MAIN_ROOT / "configs/v11_unify_bundle.json"))
    proto_meta = load_w1_protocol_meta(DATA)

    with Scope() as scope:
        print("[1/5] Loading W1, H1, NP500 baselines (v7-fix 0.518, v8-release 0.526)...", flush=True)
        w1_panel = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_v8 = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8 = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (h1_v8, np_v8):
            drop_c = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_c:
                _p.slots = _p.slots.drop(drop_c)

        key_map: dict[str, str] = {}
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        w1_v8_al = w1_panel.owners.select("qid").join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")
        w1_rr_v7 = w1_v8_al["control_rr"].to_numpy().astype(np.float64)
        w1_rr_v8 = w1_v8_al["candidate_rr"].to_numpy().astype(np.float64)

        h1_rr_v7, _, key_map = eval_issued_rr(h1_v8.base_issued, h1_v8.owners, key_map, workers=workers)
        h1_sc_v8, _ = score_bundle(h1_v8.slots, v8_bundle, sf_weights, arm="arm2")
        h1_iss_v8, key_map = issue_top25_from_scores(h1_v8.slots, h1_sc_v8, key_map, workers=workers)
        h1_rr_v8, _, key_map = eval_issued_rr(h1_iss_v8, h1_v8.owners, key_map, workers=workers)

        np_rr_v7, _, key_map = eval_issued_rr(np_v8.base_issued, np_v8.owners, key_map, workers=workers)
        np_sc_v8, _ = score_bundle(np_v8.slots, v8_bundle, sf_weights, arm="arm2")
        np_iss_v8, key_map = issue_top25_from_scores(np_v8.slots, np_sc_v8, key_map, workers=workers)
        np_rr_v8, _, key_map = eval_issued_rr(np_iss_v8, np_v8.owners, key_map, workers=workers)
        del h1_v8, np_v8
        gc.collect()

        print("[2/5] Loading v11-Unify panels & caches (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH)...", flush=True)
        w1_slots_v11, _ = apply_plugins(w1_panel.slots, _v11_plugins(V11_CACHE, "w1"))
        w1_panel.slots = w1_slots_v11
        w1_truth, key_map = _build_truth_mask(w1_panel.slots, w1_panel.owners, key_map, workers)
        w1_folds = make_family_folds(w1_panel.owners["family"].to_numpy(), n_folds=5, seed=20261129)

        h1_v11 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(V11_CACHE, "h1"))
        np_v11 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(V11_CACHE, "np500"))

        v28_dir = V11_CACHE / "su1m_v28"
        su_w1 = _load_specuni_panel_df(V11_CACHE, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        su_h1 = _load_specuni_panel_df(V11_CACHE, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        su_np = _load_specuni_panel_df(V11_CACHE, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir)

        w1_panel.slots = _attach_fh_and_specuni(w1_panel.slots, V11_CACHE / "fh_w1.parquet", su_w1)
        h1_v11.slots = _attach_fh_and_specuni(h1_v11.slots, V11_CACHE / "fh_h1.parquet", su_h1)
        np_v11.slots = _attach_fh_and_specuni(np_v11.slots, V11_CACHE / "fh_np500.parquet", su_np)

        print("[3/5] Replaying v10.6 (0.492 LB), v11-Unify (5-fold W1 OOF + H1/NP500), and v11 delta=-8...", flush=True)
        w1_rr_v106, h1_rr_v106, np_rr_v106, key_map = _replay_v106_exact(w1_panel, h1_v11, np_v11, key_map, workers)

        # Replay exact v11-Unify 5-fold OOF on W1 (matching cf_e2ev2_v28_hyb_d90)
        q_to_fold = dict(zip(w1_panel.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold[int(q)] for q in w1_panel.slots["qid"].to_list()], dtype=np.int32)
        w1_arm1_oof = np.full(w1_panel.slots.height, np.nan, dtype=np.float64)
        w1_hypm_oof = np.full(w1_panel.slots.height, np.nan, dtype=np.float64)
        w1_arm2_oof = np.full(w1_panel.slots.height, np.nan, dtype=np.float64)
        w1_d8_oof = np.full(w1_panel.slots.height, np.nan, dtype=np.float64)
        w1_pi_parts: list[pl.DataFrame] = []

        for f in range(5):
            tr_m = row_folds != f
            va_m = row_folds == f
            tr_q = w1_panel.owners.filter(pl.Series(w1_folds != f))
            tr_s = w1_panel.slots.filter(pl.Series(tr_m))
            va_s = w1_panel.slots.filter(pl.Series(va_m))
            arm1_f = Arm1WithinFormulaModel.fit(
                tr_s,
                w1_truth[tr_m],
                tr_q,
                physics_model=v11_bundle.pure_physics,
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
            mod_tr, sc1_tr, hm_tr, _ = arm1_f.apply_to_slots(tr_s, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True)
            mod_tr_a2 = mod_tr.drop("e2e_p_absent") if "e2e_p_absent" in mod_tr.columns else mod_tr
            arm2_f = Arm2CrossChannelInterleave.fit(
                mod_tr_a2,
                sc1_tr,
                hm_tr,
                w1_truth[tr_m],
                tr_q,
                use_post_slotfill_h1_rel=True,
                pi_feature_names=v11_bundle.arm2_cross_channel.pi_feature_names,
                c3_absence_damping=0.90,
                top_k_sd=25,
                member_gap_col="__u_member",
            )
            mod_va, sc1_va, hm_va, _ = arm1_f.apply_to_slots(va_s, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True)
            mod_va_a2 = mod_va.drop("e2e_p_absent") if "e2e_p_absent" in mod_va.columns else mod_va
            sc2_va, qpi_va = arm2_f.score(mod_va_a2, sc1_va, hm_va)
            arm2_d8 = replace(arm2_f, pi_bias=arm2_f.pi_bias - 8.0)
            scd8_va, _ = arm2_d8.score(mod_va_a2, sc1_va, hm_va)
            w1_arm1_oof[va_m] = sc1_va
            w1_hypm_oof[va_m] = hm_va
            w1_arm2_oof[va_m] = sc2_va
            w1_d8_oof[va_m] = scd8_va
            w1_pi_parts.append(qpi_va)

        w1_pi_oof = pl.concat(w1_pi_parts).sort("qid")
        w1_iss_v11, key_map = issue_top25_from_scores(w1_panel.slots, w1_arm2_oof, key_map, workers=workers)
        w1_rr_v11, _, key_map = eval_issued_rr(w1_iss_v11, w1_panel.owners, key_map, workers=workers)
        w1_iss_d8, key_map = issue_top25_from_scores(w1_panel.slots, w1_d8_oof, key_map, workers=workers)
        w1_rr_d8, _, key_map = eval_issued_rr(w1_iss_d8, w1_panel.owners, key_map, workers=workers)

        def _score_v11_and_d8(panel):
            mod, sc1, hm, _ = v11_bundle.arm1_within_formula.apply_to_slots(
                panel.slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
            )
            mod_a2 = mod.drop("e2e_p_absent") if "e2e_p_absent" in mod.columns else mod
            sc2, qpi = v11_bundle.arm2_cross_channel.score(mod_a2, sc1, hm)
            a2_d8 = replace(v11_bundle.arm2_cross_channel, pi_bias=v11_bundle.arm2_cross_channel.pi_bias - 8.0)
            scd8, _ = a2_d8.score(mod_a2, sc1, hm)
            return sc1, hm, sc2, scd8, qpi

        h1_sc1, h1_hm, h1_sc2, h1_scd8, h1_pi = _score_v11_and_d8(h1_v11)
        h1_iss_v11, key_map = issue_top25_from_scores(h1_v11.slots, h1_sc2, key_map, workers=workers)
        h1_rr_v11, _, key_map = eval_issued_rr(h1_iss_v11, h1_v11.owners, key_map, workers=workers)
        h1_iss_d8, key_map = issue_top25_from_scores(h1_v11.slots, h1_scd8, key_map, workers=workers)
        h1_rr_d8, _, key_map = eval_issued_rr(h1_iss_d8, h1_v11.owners, key_map, workers=workers)

        np_sc1, np_hm, np_sc2, np_scd8, np_pi = _score_v11_and_d8(np_v11)
        np_iss_v11, key_map = issue_top25_from_scores(np_v11.slots, np_sc2, key_map, workers=workers)
        np_rr_v11, _, key_map = eval_issued_rr(np_iss_v11, np_v11.owners, key_map, workers=workers)
        np_iss_d8, key_map = issue_top25_from_scores(np_v11.slots, np_scd8, key_map, workers=workers)
        np_rr_d8, _, key_map = eval_issued_rr(np_iss_d8, np_v11.owners, key_map, workers=workers)

        # ---- 1. Board-Matched Gate & Retrodiction Test ----
        systems = {}
        for name, (wr, hr, nr) in (
            ("v7-fix", (w1_rr_v7, h1_rr_v7, np_rr_v7)),
            ("v8-release", (w1_rr_v8, h1_rr_v8, np_rr_v8)),
            ("v10.6", (w1_rr_v106, h1_rr_v106, np_rr_v106)),
            ("v11-Unify", (w1_rr_v11, h1_rr_v11, np_rr_v11)),
            ("v11-Unify-d8", (w1_rr_d8, h1_rr_d8, np_rr_d8)),
        ):
            systems[name] = compute_bmg_scalar(
                w1_rr=wr, w1_owners=w1_panel.owners, h1_rr=hr, np500_rr=nr, protocol_meta=proto_meta
            )

        retro = check_retrodiction(systems, {"v8-release": 0.526, "v7-fix": 0.518, "v10.6": 0.492})
        bmg_v11_vs_v8 = evaluate_board_matched_gate(
            w1_rr=w1_rr_v11,
            w1_owners=w1_panel.owners,
            h1_rr=h1_rr_v11,
            h1_owners=h1_v11.owners,
            np500_rr=np_rr_v11,
            np500_owners=np_v11.owners,
            baseline={"w1": w1_rr_v8, "h1": h1_rr_v8, "np500": np_rr_v8},
            protocol_meta=proto_meta,
        )

        print("\n=== DELIVERABLE 1: BOARD-MATCHED GATE RETRODICTION ===", flush=True)
        print(f"  LB order       : {retro['lb_order']}", flush=True)
        print(f"  BMG order      : {retro['bmg_order']} (exact_match={retro['exact_rank_match']}, R2={retro['r2']})", flush=True)
        print(f"  W1-Board order : {retro['w1_board_order']} | H1-only order (BROKEN): {retro['h1_only_order']}", flush=True)
        for nm, s in systems.items():
            print(
                f"  {nm:14s}: BMG={s['bmg']:.5f} | W1_Board={s['w1_board_weighted']:.5f} EnvNP={s['w1_envnp']:.5f} "
                f"C1={s['w1_c1']:.5f} C2={s['w1_c2']:.5f} C3(np/nppub/e180)={s['w1_c3_np']:.4f}/{s['w1_c3_nppub']:.4f}/{s['w1_c3_e180']:.4f} | "
                f"H1={s['h1']:.5f} NP500={s['np500']:.5f}",
                flush=True,
            )

        # ---- 2. Exact Deduplicated v11 Issuance Oracles ----
        print("\n[4/5] Computing Exact Deduplicated v11 Issuance Oracles...", flush=True)
        or_w1, key_map = _compute_dedup_oracles(w1_panel.slots, w1_panel.owners, w1_arm1_oof, w1_hypm_oof, w1_arm2_oof, w1_pi_oof, key_map, workers)
        or_h1, key_map = _compute_dedup_oracles(h1_v11.slots, h1_v11.owners, h1_sc1, h1_hm, h1_sc2, h1_pi, key_map, workers)
        or_np, key_map = _compute_dedup_oracles(np_v11.slots, np_v11.owners, np_sc1, np_hm, np_sc2, np_pi, key_map, workers)

        print("=== DELIVERABLE 2: EXACT DEDUPLICATED v11 ORACLES ===", flush=True)
        for nm, o in (("W1", or_w1), ("H1", or_h1), ("NP500", or_np)):
            print(f"  [{nm}] dedup_stats={o['dedup_stats']}", flush=True)
            for sl_nm, sl in o["slices"].items():
                print(
                    f"    {sl_nm:10s} (n={sl['n']:4d}): actual={sl['actual']:.5f} | mem_only={sl['member_only']:.5f} hyp_only={sl['hyp_only']:.5f} | "
                    f"oracle_interleave={sl['oracle_interleave']:.5f} (gap=+{sl['interleave_gap']:.5f}) | "
                    f"free_phys={sl['oracle_free_phys']:.5f} free_all={sl['oracle_free_all']:.5f} (within_gap=+{sl['within_channel_gap_all']:.5f}) | "
                    f"pi>0.5={sl['pi_gt_50']:.3f} hyp@1={sl['top1_hyp_rate']:.3f} m1_stolen={sl['member_r1_stolen_by_hyp']:.3f} h1_stolen={sl['hyp_r1_stolen_by_mem']:.3f}",
                    flush=True,
                )

        # ---- 3. Absolute Spectral-Fit Novelty Evidence Audit ----
        print("\n[5/5] Auditing Absolute Spectral-Fit Novelty Evidence (Claude B2)...", flush=True)
        w1_qmeta = proto_meta.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = _extract_query_meta_h1_np(
            DATA / "tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1/queries.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        )
        np_qmeta = _extract_query_meta_h1_np(
            DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
            DATA / "bench/np-series/input-v1/input/spectra_store",
        )
        # Load ana_s1 / ana_tan for W1 (from stage2) and H1/NP500 (from su6m scored_slate)
        w1_ana = pl.concat([
            pl.read_parquet(
                check_unsealed(DATA / f"tmp/kaggle_v8_composition_20261128/w1-comparator-v2/lane-{lane}/stage2.parquet"),
                columns=["qid", "ik14", "ana_s1", "ana_t1"],
            ).rename({"ana_t1": "ana_tan"})
            for lane in range(7)
        ])
        h1_ana = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_h1/h1/scored_slate.parquet"), columns=["qid", "ik14", "ana_s1", "ana_tan"])
        np_ana = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_np500/np500/scored_slate.parquet"), columns=["qid", "ik14", "ana_s1", "ana_tan"])

        w1_nov = _extract_best_member_novelty_table(
            w1_panel.slots, w1_qmeta, DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/w1.parquet", w1_ana
        )
        h1_nov = _extract_best_member_novelty_table(
            h1_v11.slots, h1_qmeta, DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/h1.parquet", h1_ana
        )
        np_nov = _extract_best_member_novelty_table(
            np_v11.slots, np_qmeta, DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/np500.parquet", np_ana
        )
        nov_audit = _audit_absolute_novelty(w1_nov, w1_panel.owners, w1_folds, h1_nov, np_nov)
        print("=== DELIVERABLE 3: ABSOLUTE SPECTRAL-FIT NOVELTY AUDIT (Claude B2) ===", flush=True)
        print(
            f"  {'feature':18s} | {'raw C3vC2':>9s} {'raw C3vH1':>9s} {'raw C3vNP':>9s} | "
            f"{'conf C3vC2':>10s} {'conf C3vNP0':>11s} {'conf C3vH1':>10s} {'conf C3vNP5':>11s} | {'z_med(C2/C3/H1/NP)':>22s}",
            flush=True,
        )
        for feat, d in nov_audit.items():
            print(
                f"  {feat:18s} | {d['raw_auc_c3_vs_c2_nppub']:9.4f} {d['raw_auc_c3_vs_h1']:9.4f} {d['raw_auc_c3_vs_np500']:9.4f} | "
                f"{d['conf_auc_c3_vs_c2_nppub']:10.4f} {d['conf_auc_c3_vs_c2_np']:11.4f} {d['conf_auc_c3_vs_h1']:10.4f} {d['conf_auc_c3_vs_np500']:11.4f} | "
                f"{d['c2_conf_z_median']:+.2f}/{d['c3_conf_z_median']:+.2f}/{d['h1_conf_z_median']:+.2f}/{d['np500_conf_z_median']:+.2f}",
                flush=True,
            )

        out = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "systems": systems,
            "retrodiction": retro,
            "bmg_v11_vs_v8": bmg_v11_vs_v8,
            "oracles": {"w1": or_w1, "h1": or_h1, "np500": or_np},
            "novelty_audit": nov_audit,
        }
        out_p = OUT_DIR / "diag_oracles_retrodiction.json"
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\n[DONE] Saved diagnostics to {out_p} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
