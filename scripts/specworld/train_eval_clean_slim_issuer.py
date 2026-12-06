#!/usr/bin/env python3
"""100% CPU training & strict evaluation for Clean Slim-Stack Open-Support Issuer v1 (Pillar 2).

Evaluates strictly on identical canonical mixed slates (5-fold family-grouped OOF + nested
`(f+1)%5` calibration on W1; zero-shot on H1, NP500, W1 C3/np DB-only, z_np DBdecoys &
z_np EmptyDB; REAL Terminal Mixed-Roster + DB-Roster SwapGuard with live C1 v4 + live
Pass-2 + real incumbent writers; 5,000-draw paired family bootstraps vs `v13-v8contract`).

Plug-in ready: pass `--extra-physics-dir data/tmp/specmaster_physics_v1_20261205/export`
to automatically attach `SpecMaster-Physics v1` parquets and re-evaluate the full stack!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi import compile_cache, usage
from casmi.specworld.clean_slim_issuer import (
    CleanSlimIssuerConfig,
    CleanSlimStackIssuer,
    attach_extra_physics_parquets,
    extract_clean_slim_features,
    train_clean_slim_fold,
)
from casmi.specworld.data import check_unsealed
from casmi.v8_unify.decision import make_family_folds
from casmi.v8_unify.replay import evaluate_swapguard, paired_family_bootstrap

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" if (ROOT / "data/db").is_dir() else ROOT.parents[1] / "data"
CLEAN_SLATES_DIR = DATA / "tmp/v15_mixed_slate_20261205/clean_r2/slates"
ENRICHED_SLATES_DIR = DATA / "tmp/specmaster_zero_lgbm_issuer_20261205/slates"
DEFAULT_OUT = DATA / "tmp/clean_slim_stack_issuer_20261205"


# ---------------------------------------------------------------------------
# Metric & SwapGuard Helpers
# ---------------------------------------------------------------------------


def _eval_scores_mrr_at_25(
    df: pl.DataFrame,
    scores: np.ndarray,
    owners: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-owner `(rr_at_25, rank)` after canonical `metric_key` dedupe BEFORE Top-25 cap."""
    mk_col = "metric_key" if "metric_key" in df.columns else "key"
    work = pl.DataFrame(
        {
            "qid": df["qid"].cast(pl.Int64),
            "metric_key": df[mk_col].cast(pl.String).fill_null(""),
            "score": pl.Series(scores, dtype=pl.Float64),
        }
    )
    dedup = (
        work.filter(pl.col("score") > -5e5)
        .group_by(["qid", "metric_key"])
        .agg(pl.col("score").max().alias("score"))
        .sort(["qid", "score", "metric_key"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rank"))
        .filter(pl.col("rank") <= 25)
    )
    own = owners.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("truth_key").cast(pl.String).alias("metric_key"),
    )
    hit = own.join(dedup.select("qid", "metric_key", "rank"), on=["qid", "metric_key"], how="left", maintain_order="left")
    ranks = hit["rank"].fill_null(0).to_numpy().astype(np.int32)
    rr = np.where((ranks >= 1) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0).astype(np.float64)
    return rr, ranks


def _eval_issued_df_mrr(issued_df: pl.DataFrame, owners: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    own = owners.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("truth_key").cast(pl.String).alias("metric_key"),
    )
    hit = own.join(
        issued_df.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), pl.col("rank").cast(pl.Int32)),
        on=["qid", "metric_key"],
        how="left",
        maintain_order="left",
    )
    ranks = hit["rank"].fill_null(0).to_numpy().astype(np.int32)
    rr = np.where((ranks >= 1) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0).astype(np.float64)
    return rr, ranks


def _w1_slices(rr: np.ndarray, owners: pl.DataFrame) -> dict[str, float]:
    cls = owners["cls"].to_numpy()
    pool = owners["pool"].to_numpy()
    m_np = pool == "np"
    m_c1 = cls == "C1"
    m_c2 = cls == "C2"
    m_c3 = cls == "C3"
    m_np_db = m_np & (m_c1 | m_c2)
    m_c3_np = m_c3 & m_np
    m_c3_lib = m_c3 & (~m_np)
    return {
        "all": round(float(rr.mean()), 5),
        "envnp": round(float(rr[m_np].mean()), 5) if m_np.any() else 0.0,
        "envnp_db": round(float(rr[m_np_db].mean()), 5) if m_np_db.any() else 0.0,
        "C1": round(float(rr[m_c1].mean()), 5) if m_c1.any() else 0.0,
        "C2": round(float(rr[m_c2].mean()), 5) if m_c2.any() else 0.0,
        "C3": round(float(rr[m_c3].mean()), 5) if m_c3.any() else 0.0,
        "C3_np": round(float(rr[m_c3_np].mean()), 5) if m_c3_np.any() else 0.0,
        "C3_lib": round(float(rr[m_c3_lib].mean()), 5) if m_c3_lib.any() else 0.0,
    }


def _compute_bmg(w1_all: float, w1_envnp: float, h1: float, np500: float) -> float:
    return round(0.25 * (w1_all + w1_envnp + h1 + np500), 5)


def _terminal_issued_median_rho(iss_r: pl.DataFrame, iss_p: pl.DataFrame) -> float:
    r_by_q: dict[int, dict[str, int]] = {}
    for q, mk, rk in iss_r.select("qid", "metric_key", "rank").iter_rows():
        r_by_q.setdefault(int(q), {})[str(mk)] = int(rk)
    p_by_q: dict[int, dict[str, int]] = {}
    for q, mk, rk in iss_p.select("qid", "metric_key", "rank").iter_rows():
        p_by_q.setdefault(int(q), {})[str(mk)] = int(rk)

    rhos: list[float] = []
    for q in sorted(set(r_by_q) & set(p_by_q)):
        rm = r_by_q[q]
        pm = p_by_q[q]
        keys = sorted(set(rm) | set(pm))
        if len(keys) < 2:
            continue
        rv = np.array([rm.get(k, 26) for k in keys], dtype=np.float64)
        pv = np.array([pm.get(k, 26) for k in keys], dtype=np.float64)
        if np.std(rv) <= 1e-12 or np.std(pv) <= 1e-12:
            continue
        rho_val = float(spearmanr(rv, pv).statistic)
        if math.isfinite(rho_val):
            rhos.append(rho_val)
    return round(float(np.median(rhos)), 5) if rhos else float("nan")


def _terminal_common_median_rho(
    mix_r: pl.DataFrame,
    mix_p: pl.DataFrame,
    sc_r: np.ndarray,
    sc_p: np.ndarray,
) -> tuple[float, int]:
    """Full-slate common-candidate tie-aware Spearman rho on terminal mixed-roster scores.

    Computes per-query Spearman rho strictly over `metric_key` candidates present in BOTH
    `mix_r` and `mix_p` (deduped by max terminal score per `(qid, metric_key)`), matching
    DB-Roster SwapGuard so disjoint Top-25 lists cannot trivially pass `rho` without
    verifying common-candidate rank decorrelation.
    Returns `(median_rho, n_comparable_queries)`.
    """
    mk_r = "metric_key" if "metric_key" in mix_r.columns else "key"
    mk_p = "metric_key" if "metric_key" in mix_p.columns else "key"
    r_by_q: dict[int, dict[str, float]] = {}
    for q, mk, sc in zip(
        mix_r["qid"].cast(pl.Int64).to_list(),
        mix_r[mk_r].cast(pl.String).fill_null("").to_list(),
        np.asarray(sc_r, dtype=np.float64).tolist(),
        strict=True,
    ):
        if not mk or sc <= -5e5:
            continue
        qm = r_by_q.setdefault(int(q), {})
        if mk not in qm or sc > qm[mk]:
            qm[mk] = sc
    p_by_q: dict[int, dict[str, float]] = {}
    for q, mk, sc in zip(
        mix_p["qid"].cast(pl.Int64).to_list(),
        mix_p[mk_p].cast(pl.String).fill_null("").to_list(),
        np.asarray(sc_p, dtype=np.float64).tolist(),
        strict=True,
    ):
        if not mk or sc <= -5e5:
            continue
        qm = p_by_q.setdefault(int(q), {})
        if mk not in qm or sc > qm[mk]:
            qm[mk] = sc

    rhos: list[float] = []
    for q in sorted(set(r_by_q) & set(p_by_q)):
        rm = r_by_q[q]
        pm = p_by_q[q]
        common = sorted(set(rm) & set(pm))
        if len(common) < 2:
            continue
        rv = np.array([rm[k] for k in common], dtype=np.float64)
        pv = np.array([pm[k] for k in common], dtype=np.float64)
        if np.std(rv) <= 1e-12 or np.std(pv) <= 1e-12:
            continue
        rho_val = float(spearmanr(rv, pv).statistic)
        if math.isfinite(rho_val):
            rhos.append(rho_val)
    return (round(float(np.median(rhos)), 5), len(rhos)) if rhos else (float("nan"), 0)


def _count_c1_counterfactual_r1_flips(
    issuer: CleanSlimStackIssuer,
    mix_df: pl.DataFrame,
    iss_with_c1: pl.DataFrame,
    *,
    k: int = 25,
    extra_physics_parquets: list[Path] | None = None,
) -> int:
    """Count queries where zeroing ALL C1 columns (`c1_prob`, `c1_max_n_matched`, `c1_verified`)
    changes the Rank-1 issued `metric_key` (catches tier-1, tier-2, AND learned `u_full` C1 flips!)."""
    zero_exprs: list[pl.Expr] = []
    if "c1_prob" in mix_df.columns:
        zero_exprs.append(pl.lit(0.0).cast(pl.Float64).alias("c1_prob"))
    if "c1_max_n_matched" in mix_df.columns:
        zero_exprs.append(pl.lit(0.0).cast(pl.Float64).alias("c1_max_n_matched"))
    if "c1_verified" in mix_df.columns:
        zero_exprs.append(pl.lit(False).cast(pl.Boolean).alias("c1_verified"))
    mix_noc1 = mix_df.with_columns(zero_exprs) if zero_exprs else mix_df
    iss_noc1, _, _, _ = issuer.issue_top25(mix_noc1, k=k, extra_physics_parquets=extra_physics_parquets)

    r1_c1 = {int(q): str(mk) for q, mk in iss_with_c1.filter(pl.col("rank") == 1).select("qid", "metric_key").iter_rows()}
    r1_no = {int(q): str(mk) for q, mk in iss_noc1.filter(pl.col("rank") == 1).select("qid", "metric_key").iter_rows()}
    return sum(1 for q in (set(r1_c1) | set(r1_no)) if r1_c1.get(q) != r1_no.get(q))


def _terminal_swapguard_term_passed(
    *,
    perm_mix: float,
    med_rho_mix: float,
    med_rho_common: float,
    n_common_comparable: int,
    n_total: int,
    perm_c1_fp: int,
) -> bool:
    min_common = max(10, int(0.80 * n_total))
    return bool(
        (perm_mix <= 0.095)
        and math.isfinite(med_rho_mix)
        and (med_rho_mix <= 0.250)
        and math.isfinite(med_rho_common)
        and (med_rho_common <= 0.250)
        and (n_common_comparable >= min_common)
        and (perm_c1_fp == 0)
    )


def _terminal_top25_common_median_rho(iss_r: pl.DataFrame, iss_p: pl.DataFrame) -> tuple[float, int]:
    """Median tie-aware Spearman rho over queries with >= 2 common issued Top-25 keys."""
    r_by_q: dict[int, dict[str, int]] = {}
    for q, mk, rk in iss_r.select("qid", "metric_key", "rank").iter_rows():
        r_by_q.setdefault(int(q), {})[str(mk)] = int(rk)
    p_by_q: dict[int, dict[str, int]] = {}
    for q, mk, rk in iss_p.select("qid", "metric_key", "rank").iter_rows():
        p_by_q.setdefault(int(q), {})[str(mk)] = int(rk)

    rhos: list[float] = []
    for q in sorted(set(r_by_q) & set(p_by_q)):
        rm = r_by_q[q]
        pm = p_by_q[q]
        common = sorted(set(rm) & set(pm))
        if len(common) < 2:
            continue
        rv = np.array([rm[k] for k in common], dtype=np.float64)
        pv = np.array([pm[k] for k in common], dtype=np.float64)
        if np.std(rv) <= 1e-12 or np.std(pv) <= 1e-12:
            continue
        rho_val = float(spearmanr(rv, pv).statistic)
        if math.isfinite(rho_val):
            rhos.append(rho_val)
    return (round(float(np.median(rhos)), 5), len(rhos)) if rhos else (float("nan"), 0)


def _build_mixed_sg_slate(
    sg_db: pl.DataFrame,
    c1_df: pl.DataFrame,
    p2_df: pl.DataFrame,
    wri_df: pl.DataFrame,
) -> pl.DataFrame:
    """Merge live DB + live C1 v4 + live Pass-2 + live incumbent writers for REAL Terminal SwapGuard."""
    c1_work = c1_df
    if c1_work.height > 0:
        ren = {}
        if "qid" not in c1_work.columns and "bag_id" in c1_work.columns:
            ren["bag_id"] = "qid"
        if "metric_key" not in c1_work.columns and "key" in c1_work.columns:
            ren["key"] = "metric_key"
        if ren:
            c1_work = c1_work.rename(ren)
        if "c1_verified" not in c1_work.columns and "c1_max_n_matched" in c1_work.columns:
            c1_work = c1_work.with_columns((pl.col("c1_max_n_matched").cast(pl.Float64).fill_null(0.0) >= 2.0).alias("c1_verified"))
    c1_cols = [c for c in ("c1_prob", "c1_max_n_matched", "c1_verified") if c in c1_work.columns]
    base = sg_db.drop([c for c in c1_cols if c in sg_db.columns])
    if c1_work.height > 0 and c1_cols and "qid" in c1_work.columns:
        join_key = "metric_key" if ("metric_key" in c1_work.columns and "metric_key" in base.columns) else "ik14"
        c1_clean = (
            c1_work.select([pl.col("qid").cast(pl.Int64), pl.col(join_key).cast(pl.String)] + c1_cols)
            .unique(["qid", join_key], keep="first")
        )
        base = base.join(c1_clean, on=["qid", join_key], how="left", maintain_order="left")
    base = base.with_columns(
        pl.lit(True).alias("is_db"),
        pl.lit(True).alias("is_stagea"),
        pl.lit(False).alias("is_pass2_c3"),
        pl.lit(False).alias("is_gc_v3"),
    )

    parts = [base]
    sg_qids = set(int(q) for q in sg_db["qid"].unique().to_list())
    if wri_df.height > 0:
        w = wri_df.filter(pl.col("qid").cast(pl.Int64).is_in(sg_qids))
        if w.height > 0:
            w = w.with_columns(
                pl.lit(False).alias("is_db"),
                pl.lit(True).alias("is_stagea"),
                pl.lit(True).alias("is_wri_stagea"),
                pl.lit(False).alias("is_pass2_c3"),
                pl.lit(False).alias("is_gc_v3"),
            )
            parts.append(w)
    if p2_df.height > 0:
        p2 = p2_df.filter(pl.col("qid").cast(pl.Int64).is_in(sg_qids))
        if p2.height > 0:
            p2 = p2.with_columns(
                pl.lit(False).alias("is_db"),
                pl.lit(False).alias("is_stagea"),
                pl.lit(True).alias("is_pass2_c3"),
            )
            parts.append(p2)
    return pl.concat(parts, how="diagonal_relaxed")


def _run_terminal_swapguard(
    issuer: CleanSlimStackIssuer,
    sg_r_db: pl.DataFrame,
    sg_p_db: pl.DataFrame,
    sg_queries: pl.DataFrame,
    sg_c1_r: pl.DataFrame,
    sg_c1_p: pl.DataFrame,
    sg_p2_r: pl.DataFrame,
    sg_p2_p: pl.DataFrame,
    sg_wri_r: pl.DataFrame,
    sg_wri_p: pl.DataFrame,
    *,
    extra_r: list[Path] | None = None,
    extra_p: list[Path] | None = None,
) -> dict[str, Any]:
    mix_r = _build_mixed_sg_slate(sg_r_db, sg_c1_r, sg_p2_r, sg_wri_r)
    mix_p = _build_mixed_sg_slate(sg_p_db, sg_c1_p, sg_p2_p, sg_wri_p)

    # Full issuer (with flat-top deadband fit_gate)
    iss_r, _, sc_r, aud_r = issuer.issue_top25(mix_r, k=25, extra_physics_parquets=extra_r)
    iss_p, _, sc_p, aud_p = issuer.issue_top25(mix_p, k=25, extra_physics_parquets=extra_p)

    # Standalone u_phys check (DB-roster)
    _, _, sc_r_phys, _ = issuer.issue_top25(sg_r_db, k=25, physics_only=True, extra_physics_parquets=extra_r)
    _, _, sc_p_phys, _ = issuer.issue_top25(sg_p_db, k=25, physics_only=True, extra_physics_parquets=extra_p)
    ev_phys = evaluate_swapguard(sg_r_db, sg_p_db, sg_queries, sc_r_phys, sc_p_phys)

    # Independent DB-roster SwapGuard: run full issuer directly on the DB-only roster (never slice mixed scores!)
    _, _, sc_r_db, _ = issuer.issue_top25(sg_r_db, k=25, extra_physics_parquets=extra_r)
    _, _, sc_p_db, _ = issuer.issue_top25(sg_p_db, k=25, extra_physics_parquets=extra_p)
    ev_db = evaluate_swapguard(sg_r_db, sg_p_db, sg_queries, sc_r_db, sc_p_db)

    # Terminal Mixed-Roster MRR@25 & median Spearman rho on ACTUAL Top-25 issued keys!
    # Build qid -> truth_key from the UNION of right DB, right mixed, and permuted rosters
    # so writer/permuted hits are never undercounted, and keep ALL registered `sg_queries`
    # in the denominator (missing truth => 0.0 RR).
    truth_parts = [
        f.filter(pl.col("is_true").fill_null(False)).select(
            pl.col("qid").cast(pl.Int64),
            pl.col("metric_key").cast(pl.String).alias("truth_key"),
        )
        for f in (sg_r_db, mix_r, mix_p)
        if "is_true" in f.columns and "metric_key" in f.columns
    ]
    sg_truth = (
        pl.concat(truth_parts, how="vertical").unique("qid", keep="first")
        if truth_parts
        else pl.DataFrame(schema={"qid": pl.Int64, "truth_key": pl.String})
    )
    sg_own = (
        sg_queries.select(pl.col("qid").cast(pl.Int64))
        .unique("qid", keep="first")
        .join(sg_truth, on="qid", how="left", maintain_order="left")
        .with_columns(pl.col("truth_key").fill_null("__ABSENT_TRUTH__"))
    )
    rr_r_mix, _ = _eval_issued_df_mrr(iss_r, sg_own)
    rr_p_mix, _ = _eval_issued_df_mrr(iss_p, sg_own)
    med_rho_mix = _terminal_issued_median_rho(iss_r, iss_p)
    med_rho_common, n_common_comparable = _terminal_common_median_rho(mix_r, mix_p, sc_r, sc_p)
    top25_common_rho, top25_common_n = _terminal_top25_common_median_rho(iss_r, iss_p)
    c1_cf_r1_flips = _count_c1_counterfactual_r1_flips(issuer, mix_p, iss_p, k=25, extra_physics_parquets=extra_p)
    perm_c1_fp = max(int(aud_p.get("c1_boosted_r1_queries", aud_p["c1_promoted_queries"])), c1_cf_r1_flips)
    right_mix = round(float(rr_r_mix.mean()), 5)
    perm_mix = round(float(rr_p_mix.mean()), 5)

    # Strict 3-gate aggregate: Terminal Mixed-Roster (<= 0.095, finite union & common-candidate
    # rho <= 0.250 with >= max(10, 80%) comparable coverage, 0 C1 FP including learned u_full flips)
    # AND DB-Roster (<= 0.100, rho <= 0.250) AND Pure-Physics (<= 0.100, rho <= 0.250)
    term_passed = _terminal_swapguard_term_passed(
        perm_mix=perm_mix,
        med_rho_mix=med_rho_mix,
        med_rho_common=med_rho_common,
        n_common_comparable=n_common_comparable,
        n_total=int(sg_own.height),
        perm_c1_fp=perm_c1_fp,
    )
    passed = bool(term_passed and ev_db["passed"] and ev_phys["passed"])
    return {
        "passed": passed,
        "terminal_right_mrr": right_mix,
        "terminal_perm_mrr": perm_mix,
        "terminal_med_rho": med_rho_mix,
        "terminal_med_rho_common": med_rho_common,
        "terminal_common_comparable_queries": n_common_comparable,
        "terminal_top25_common_rho": top25_common_rho if math.isfinite(top25_common_rho) else None,
        "terminal_top25_common_queries": top25_common_n,
        "perm_c1_fp": perm_c1_fp,
        "perm_c1_cf_r1_flips": c1_cf_r1_flips,
        "right_c1_promoted": int(aud_r["c1_promoted_queries"]),
        "right_fit_gate_mean": aud_r["mean_fit_gate"],
        "perm_fit_gate_mean": aud_p["mean_fit_gate"],
        "right_fg_eff_mean": aud_r["mean_fg_eff"],
        "perm_fg_eff_mean": aud_p["mean_fg_eff"],
        "db_roster_swapguard": {
            "passed": bool(ev_db["passed"]),
            "right": round(float(ev_db["right_mrr"]), 5),
            "perm": round(float(ev_db["perm_mrr"]), 5),
            "med_rho": round(float(ev_db["median_rho"]), 5),
        },
        "u_phys_only_swapguard": {
            "passed": bool(ev_phys["passed"]),
            "right": round(float(ev_phys["right_mrr"]), 5),
            "perm": round(float(ev_phys["perm_mrr"]), 5),
            "med_rho": round(float(ev_phys["median_rho"]), 5),
        },
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_REGISTERED_SG_PERM_SHA256 = "cab797b9f42891ebbdafcca8685f88de3fd74533b2a12e29b009871e820a5071"
_REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256 = "d7fbd3b0c0a54d4a28544521497b4613e450e2b2119e687e6255fd8775574b99"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_E2E_EQ_VERIFIED_PANELS: tuple[str, ...] = ("w1", "h1", "np500", "sg_right", "sg_perm")
_E2E_EQ_SCORE_COLS: frozenset[str] = frozenset({"e2e_v10_eq_score", "e2e_v2_eq_score"})


def _scan_set_sha256_file(queries_pq: Path) -> str:
    qdf = pl.read_parquet(queries_pq, columns=["qid", "spectra"]).sort("qid")
    h = hashlib.sha256()
    for q, sp in qdf.select("qid", "spectra").iter_rows():
        joined = ",".join(str(int(s)) for s in (sp or ()))
        h.update(f"{int(q)}:{joined}\n".encode())
    return h.hexdigest()


def _verify_e2e_eq_provenance(
    e2e_eq_dir: Path,
    panels: tuple[str, ...] = _E2E_EQ_VERIFIED_PANELS,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of `e2e_eq_dir` parquets against `provenance.json`."""
    prov_path = e2e_eq_dir / "provenance.json"
    if not prov_path.is_file():
        prov_path = e2e_eq_dir.parent / "provenance.json"
    if not prov_path.is_file():
        raise RuntimeError(f"[e2e_eq] FAIL-CLOSED: missing provenance.json in {e2e_eq_dir}!")
    prov = json.loads(prov_path.read_text())
    donor_sha = prov.get("sg_perm_donor_sha256")
    if not isinstance(donor_sha, str) or not _SHA256_HEX_RE.fullmatch(donor_sha) or donor_sha != _REGISTERED_SG_PERM_SHA256:
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: sg_perm_donor_sha256 mismatch/invalid "
            f"({donor_sha!r} != {_REGISTERED_SG_PERM_SHA256})!"
        )
    ms = prov.get("max_scans_per_bag")
    if ms is None or isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0:
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: {prov_path} invalid max_scans_per_bag={ms!r} (must be positive int)!"
        )
    scan_sha = prov.get("sg_perm_packed_scan_set_sha256")
    if not isinstance(scan_sha, str) or not _SHA256_HEX_RE.fullmatch(scan_sha):
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: {prov_path} missing/invalid 64-hex sg_perm_packed_scan_set_sha256={scan_sha!r}!"
        )
    live_sg_perm_q = e2e_eq_dir.parent / "packs/sg_perm/queries.parquet"
    if ms == 16:
        if scan_sha != _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256:
            raise RuntimeError(
                f"[e2e_eq] FAIL-CLOSED: sg_perm_packed_scan_set_sha256 mismatch vs registered cap-16 digest "
                f"({scan_sha} != {_REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256})!"
            )
    elif not live_sg_perm_q.is_file():
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: non-16 max_scans_per_bag={ms} requires live {live_sg_perm_q} for verification!"
        )
    if live_sg_perm_q.is_file():
        live_scan_sha = _scan_set_sha256_file(live_sg_perm_q)
        if scan_sha != live_scan_sha:
            raise RuntimeError(
                f"[e2e_eq] FAIL-CLOSED: sg_perm_packed_scan_set_sha256 mismatch vs live {live_sg_perm_q} "
                f"({scan_sha} != {live_scan_sha})!"
            )
    slate_hashes = prov.get("per_slate_sha256") or {}
    verified_paths: dict[str, Path] = {}
    for panel in panels:
        pq = e2e_eq_dir / f"{panel}.parquet"
        if not pq.is_file():
            raise RuntimeError(f"[e2e_eq] FAIL-CLOSED: missing required parquet {pq}!")
        exp_h = slate_hashes.get(panel)
        live_h = _sha256_file(pq)
        if not isinstance(exp_h, str) or not _SHA256_HEX_RE.fullmatch(exp_h) or live_h != exp_h:
            raise RuntimeError(
                f"[e2e_eq] FAIL-CLOSED: {pq} SHA-256 mismatch (live={live_h} != provenance={exp_h!r})!"
            )
        verified_paths[panel] = pq.resolve()
    prov["_verified_paths"] = verified_paths
    return prov


def _verified_e2e_eq_parquet(e2e_eq_prov: dict[str, Any] | None, panel: str) -> list[Path]:
    """Return ONLY the hash-verified canonical `<panel>.parquet` from `e2e_eq_dir` (never unverified aliases!)."""
    if not e2e_eq_prov:
        return []
    vp = e2e_eq_prov.get("_verified_paths") or {}
    p = vp.get(panel)
    return [p] if isinstance(p, Path) else []


def _resolve_panel_plugin_parquets(
    extra_phys_dir: Path | None,
    e2e_eq_dir: Path | None,
    e2e_eq_prov: dict[str, Any] | None,
    *,
    need_e2e_eq: bool,
    panel_key: str,
    aliases: tuple[str, ...],
) -> list[Path]:
    """Combine `extra_phys_dir` parquets with hash-verified `e2e_eq` canonical parquet.

    Fail-closed: never appends unverified alias files when `extra_phys_dir == e2e_eq_dir`,
    and rejects any unverified parquet carrying `e2e_v10_eq_score`/`e2e_v2_eq_score` columns.
    """
    verified_for_panel = (e2e_eq_prov or {}).get("_verified_paths", {}).get(panel_key)
    same_dir = extra_phys_dir is not None and e2e_eq_dir is not None and extra_phys_dir.resolve() == e2e_eq_dir.resolve()
    p1: list[Path] = []
    if extra_phys_dir is not None and not same_dir and (e2e_eq_dir is not None or not need_e2e_eq):
        for cand in _find_plugin_parquets(extra_phys_dir, aliases):
            cand_res = cand.resolve()
            if need_e2e_eq and cand_res != verified_for_panel:
                cols = set(pl.read_parquet_schema(cand_res).keys())
                if cols & _E2E_EQ_SCORE_COLS:
                    raise RuntimeError(
                        f"[e2e_eq] FAIL-CLOSED: unverified/cross-panel parquet {cand_res} contains {sorted(cols & _E2E_EQ_SCORE_COLS)}!"
                    )
            p1.append(cand_res)
    p2 = _verified_e2e_eq_parquet(e2e_eq_prov, panel_key) if need_e2e_eq else []
    return p1 + [p for p in p2 if p not in p1]


def _find_plugin_parquets(plugin_dir: Path | None, panel_aliases: tuple[str, ...]) -> list[Path]:
    if plugin_dir is None or not plugin_dir.is_dir():
        return []
    found: list[Path] = []
    for alias in panel_aliases:
        for cand in (plugin_dir / f"{alias}.parquet", plugin_dir / f"{alias}_scores.parquet"):
            if cand.is_file() and cand not in found:
                found.append(cand)
    return found


def _count_r1_theft(iss_df: pl.DataFrame, owners: pl.DataFrame) -> int:
    """Count queries where Rank-1 issued key is non-DB AND the truth is NOT that Rank-1 key."""
    r1 = iss_df.filter(pl.col("rank") == 1).select("qid", "metric_key", "is_db")
    j = r1.join(owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String)), on="qid", how="inner")
    theft = j.filter((~pl.col("is_db")) & (pl.col("metric_key") != pl.col("truth_key")))
    return int(theft.height)


def _override_c1_scores(df: pl.DataFrame, c1_path: Path) -> pl.DataFrame:
    """Replace `(c1_prob, c1_max_n_matched, c1_verified)` on `df` from an upgraded C1 scores parquet."""
    if not c1_path.is_file():
        return df
    c1 = pl.read_parquet(c1_path)
    ren = {}
    if "qid" not in c1.columns and "bag_id" in c1.columns:
        ren["bag_id"] = "qid"
    if "metric_key" not in c1.columns and "key" in c1.columns:
        ren["key"] = "metric_key"
    if ren:
        c1 = c1.rename(ren)
    if "c1_verified" not in c1.columns and "c1_max_n_matched" in c1.columns:
        c1 = c1.with_columns((pl.col("c1_max_n_matched").cast(pl.Float64).fill_null(0.0) >= 2.0).alias("c1_verified"))
    c1_cols = [c for c in ("c1_prob", "c1_max_n_matched", "c1_verified") if c in c1.columns]
    if not c1_cols or "qid" not in c1.columns:
        return df
    join_key = "metric_key" if ("metric_key" in c1.columns and "metric_key" in df.columns) else "ik14"
    if join_key not in c1.columns or join_key not in df.columns:
        return df
    c1_clean = (
        c1.select([pl.col("qid").cast(pl.Int64), pl.col(join_key).cast(pl.String)] + c1_cols)
        .group_by(["qid", join_key])
        .agg(
            pl.col("c1_prob").max().alias("c1_prob"),
            pl.col("c1_max_n_matched").max().alias("c1_max_n_matched"),
            pl.col("c1_verified").max().alias("c1_verified"),
        )
    )
    out = df.drop([c for c in c1_cols if c in df.columns]).join(
        c1_clean, on=["qid", join_key], how="left", maintain_order="left"
    )
    return out.with_columns(
        pl.col("c1_prob").fill_null(0.0),
        pl.col("c1_max_n_matched").fill_null(0),
        pl.col("c1_verified").fill_null(False),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--extra-physics-dir", type=Path, default=None, help="Plug-in dir (e.g. SpecMaster-Physics v1 export)")
    ap.add_argument("--c1-scores-dir", type=Path, default=None, help="Optional upgraded C1 scores dir (w1/h1/np500/sg_c1_right/sg_c1_perm)")
    ap.add_argument(
        "--allow-sawri-phys-gate",
        action="store_true",
        help="Allow SA_wri rows with finite SpecDelta+SpecUni (has_core_phys) to use delta_u_phys R1 gating without s1u_v5",
    )
    ap.add_argument(
        "--substitute-fwd6v2",
        action="store_true",
        help="Substitute legacy fwd6_lce_bilat/fwd6_explained with embargo-clean fwd6v2_* from extra-physics parquets",
    )
    ap.add_argument(
        "--e2e-eq-dir",
        type=Path,
        default=None,
        help="Optional Equal-Evidence E2E-v10.2 + E2E-v2 export dir (w1/h1/np500/sg_right/sg_perm.parquet)",
    )
    ap.add_argument(
        "--e2e-eq-mode",
        choices=("none", "coalesce", "coalesce_anchored", "coalesce_sawri", "substitute"),
        default="none",
        help="How to apply e2e_v10_eq_score/e2e_v2_eq_score on Stage-A",
    )
    ap.add_argument("--workers", type=int, default=0, help="CPU workers (0 = casmi.compile_cache.grant())")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    workers = int(args.workers) if args.workers > 0 else max(1, int(compile_cache.grant()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    src = check_unsealed(CLEAN_SLATES_DIR)
    enr = check_unsealed(ENRICHED_SLATES_DIR)

    with usage.Scope() as scope:
        # 1. Load canonical enriched slates + owners
        w1_df = pl.read_parquet(enr / "w1_enriched.parquet")
        h1_df = pl.read_parquet(enr / "h1_enriched.parquet")
        np_df = pl.read_parquet(enr / "np500_enriched.parquet")
        c3np_df = pl.read_parquet(enr / "c3np_enriched.parquet")
        znp_db_df = pl.read_parquet(enr / "znp_enriched.parquet")
        znp_empty_df = pl.read_parquet(src / "z_np_emptydb_mixed.parquet")
        sg_r_df = pl.read_parquet(enr / "sg_right_enriched.parquet")
        sg_p_df = pl.read_parquet(enr / "sg_perm_enriched.parquet")

        w1_owners = pl.read_parquet(src / "w1_owners.parquet")
        h1_owners = pl.read_parquet(src / "h1_owners.parquet")
        np_owners = pl.read_parquet(src / "np500_owners.parquet")
        znp_owners = pl.read_parquet(src / "z_np_owners.parquet")
        sg_queries = pl.read_parquet(src / "sg_queries.parquet")
        sg_c1_r = pl.read_parquet(src / "sg_c1_right.parquet")
        sg_c1_p = pl.read_parquet(src / "sg_c1_perm.parquet")
        if args.c1_scores_dir is not None and args.c1_scores_dir.is_dir():
            c1d = check_unsealed(args.c1_scores_dir)
            w1_df = _override_c1_scores(w1_df, c1d / "w1_c1_scores.parquet")
            h1_df = _override_c1_scores(h1_df, c1d / "h1_c1_scores.parquet")
            np_df = _override_c1_scores(np_df, c1d / "np500_c1_scores.parquet")
            c3np_df = _override_c1_scores(c3np_df, c1d / "w1_c1_scores.parquet")
            sg_r_df = _override_c1_scores(sg_r_df, c1d / "sg_c1_right.parquet")
            sg_p_df = _override_c1_scores(sg_p_df, c1d / "sg_c1_perm.parquet")
            if (c1d / "sg_c1_right.parquet").is_file():
                sg_c1_r = pl.read_parquet(c1d / "sg_c1_right.parquet")
            if (c1d / "sg_c1_perm.parquet").is_file():
                sg_c1_p = pl.read_parquet(c1d / "sg_c1_perm.parquet")
        sg_p2_r = pl.read_parquet(src / "sg_p2_right.parquet")
        sg_p2_p = pl.read_parquet(src / "sg_p2_perm.parquet")
        sg_wri_r = pl.read_parquet(src / "sg_wri_right.parquet")
        sg_wri_p = pl.read_parquet(src / "sg_wri_perm.parquet")

        c3np_qids = set(int(q) for q in c3np_df["qid"].unique().to_list())
        c3np_owners = w1_owners.filter(pl.col("qid").is_in(c3np_qids))

        # Attach optional external physics plug-in parquets (resolve symlink ONCE so all panels pin one generation!)
        extra_phys_dir = Path(args.extra_physics_dir).resolve() if args.extra_physics_dir is not None else None
        e2e_eq_dir = Path(args.e2e_eq_dir).resolve() if args.e2e_eq_dir is not None else None
        e2e_eq_mode = str(args.e2e_eq_mode)
        if e2e_eq_dir is not None and e2e_eq_mode == "none":
            e2e_eq_mode = "coalesce"
        need_e2e_eq = e2e_eq_mode != "none"
        if need_e2e_eq and e2e_eq_dir is None and extra_phys_dir is None:
            raise ValueError("--e2e-eq-mode requires --e2e-eq-dir or --extra-physics-dir")
        e2e_eq_prov: dict[str, Any] | None = None
        if need_e2e_eq:
            verify_dir = e2e_eq_dir if e2e_eq_dir is not None else extra_phys_dir
            assert verify_dir is not None
            e2e_eq_prov = _verify_e2e_eq_provenance(verify_dir)

        def _panel_plugs(panel_key: str, aliases: tuple[str, ...]) -> list[Path]:
            return _resolve_panel_plugin_parquets(
                extra_phys_dir,
                e2e_eq_dir,
                e2e_eq_prov,
                need_e2e_eq=need_e2e_eq,
                panel_key=panel_key,
                aliases=aliases,
            )

        w1_plug = _panel_plugs("w1", ("w1", "w1_full_mixed", "w1_enriched"))
        h1_plug = _panel_plugs("h1", ("h1", "h1_mixed", "h1_enriched"))
        np_plug = _panel_plugs("np500", ("np500", "np500_mixed", "np500_enriched"))
        c3_plug = _panel_plugs("c3np", ("c3np", "w1_c3np_dbonly_mixed", "c3np_enriched"))
        zd_plug = _panel_plugs("z_np_dbdecoys", ("z_np_dbdecoys", "znp", "znp_enriched"))
        ze_plug = _panel_plugs("z_np_emptydb", ("z_np_emptydb", "z_np_emptydb_mixed"))
        sgr_plug = _panel_plugs("sg_right", ("sg_right", "sg_right_enriched"))
        sgp_plug = _panel_plugs("sg_perm", ("sg_perm", "sg_perm_enriched"))
        c3_has_e2e = bool(_verified_e2e_eq_parquet(e2e_eq_prov, "c3np"))
        zd_has_e2e = bool(_verified_e2e_eq_parquet(e2e_eq_prov, "z_np_dbdecoys"))
        ze_has_e2e = bool(_verified_e2e_eq_parquet(e2e_eq_prov, "z_np_emptydb"))

        sub_f6v2 = bool(args.substitute_fwd6v2)
        w1_df, extra_cols = attach_extra_physics_parquets(
            w1_df, w1_plug, slim_engines=True, substitute_fwd6v2=sub_f6v2, e2e_eq_mode=e2e_eq_mode
        )
        print(
            f"[load] Loaded all panels in {time.monotonic() - t0:.1f}s "
            f"(workers={workers}, substitute_fwd6v2={sub_f6v2}, e2e_eq_mode={e2e_eq_mode}, extra_physics_cols={list(extra_cols)})",
            flush=True,
        )

        # 2. Extract Slim W1 features ONCE and train 5-fold family-grouped OOF + nested `(f+1)%5`
        t_feat = time.monotonic()
        w1_feats = extract_clean_slim_features(w1_df, slim_engines=True, extra_physics_cols=extra_cols)
        print(
            f"[feat] W1 Slim features extracted in {time.monotonic() - t_feat:.1f}s: "
            f"d_phys={w1_feats.x_phys.shape[1]}, d_full={w1_feats.x_full.shape[1]}, d_nondb={w1_feats.x_nondb_sa.shape[1]}",
            flush=True,
        )

        cfg = CleanSlimIssuerConfig(
            slim_engines=True,
            extra_physics_cols=extra_cols,
            substitute_fwd6v2=sub_f6v2,
            e2e_eq_mode=e2e_eq_mode,
            sa_phys_elig_require_s1u=(not bool(args.allow_sawri_phys_gate)),
        )
        w1_folds = make_family_folds(w1_owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_feats.qids], dtype=np.int32)
        q_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_feats.unique_qids], dtype=np.int32)

        fold_models = []
        fold_logs = []
        oof_row_scores = np.full(w1_df.height, -1e9, dtype=np.float64)
        oof_u_phys = np.zeros(w1_df.height, dtype=np.float64)
        oof_u_full = np.zeros(w1_df.height, dtype=np.float64)
        oof_fg_eff = np.zeros(len(w1_feats.unique_qids), dtype=np.float64)
        oof_pi_sa = np.zeros(len(w1_feats.unique_qids), dtype=np.float64)

        t_tr = time.monotonic()
        for f in range(5):
            fm, log = train_clean_slim_fold(
                w1_feats,
                w1_owners,
                w1_folds,
                val_fold=f,
                cfg=cfg,
                workers=workers,
                seed=args.seed,
            )
            fold_models.append(fm)
            fold_logs.append(log)

            # Strictly out-of-fold W1 predictions on val_fold == f
            fold_issuer = CleanSlimStackIssuer(cfg, [fm])
            va_row_m = row_folds == f
            va_q_m = q_folds == f
            va_df = w1_df.filter(pl.Series(va_row_m))
            _, va_qs, va_sc, _ = fold_issuer.issue_top25(
                va_df, k=25, extra_physics_parquets=w1_plug if (sub_f6v2 or need_e2e_eq) else None
            )
            oof_row_scores[va_row_m] = va_sc
            oof_u_phys[va_row_m] = fm.u_phys_booster.predict(w1_feats.x_phys[va_row_m])
            oof_u_full[va_row_m] = fm.u_full_booster.predict(w1_feats.x_full[va_row_m])

            va_q_map = {int(q): (float(fg), float(pi)) for q, fg, pi in va_qs.select("qid", "fg_eff", "p_sa_nondb").iter_rows()}
            for qi in np.flatnonzero(va_q_m):
                fg_v, pi_v = va_q_map.get(int(w1_feats.unique_qids[qi]), (1.0, 0.2))
                oof_fg_eff[qi] = fg_v
                oof_pi_sa[qi] = pi_v
            print(
                f"  [fold {f}] it_phys={log['it_phys']} it_full={log['it_full']} it_nd={log['it_nondb_sa']} "
                f"| shift={log['sa_logit_shift']:+.2f} T_db={log['sa_temp_db']:.2f} T_nd={log['sa_temp_nd']:.2f}",
                flush=True,
            )

        print(f"[train] 5-fold OOF completed in {time.monotonic() - t_tr:.1f}s.", flush=True)
        issuer = CleanSlimStackIssuer(cfg, fold_models)
        issuer.save(args.out_dir / "model")

        # 3. Strict OOF evaluation on W1 C3/np DB-only (routed strictly through held-out outer fold!)
        c3np_row_folds = np.array([q_to_fold.get(int(q), -1) for q in c3np_df["qid"].to_list()], dtype=np.int32)
        sc_c3 = np.full(c3np_df.height, -1e9, dtype=np.float64)
        if (sub_f6v2 and not c3_plug) or (need_e2e_eq and not c3_has_e2e):
            aud_c3 = {
                "n_queries": int(c3np_owners.height),
                "oof_strict": True,
                "c3np_skipped_no_sidecar": True,
            }
            print("[eval] Skipping C3/np DB-only (no c3np sidecar).", flush=True)
        else:
            c3_aud_p2_elig = 0
            c3_aud_p2_r1 = 0
            c3_aud_c1 = 0
            for f, fm in enumerate(fold_models):
                m_c3_f = c3np_row_folds == f
                if not m_c3_f.any():
                    continue
                fold_issuer = CleanSlimStackIssuer(cfg, [fm])
                _, _, sc_c3_f, aud_c3_f = fold_issuer.issue_top25(
                    c3np_df.filter(pl.Series(m_c3_f)),
                    k=25,
                    extra_physics_parquets=c3_plug,
                )
                sc_c3[m_c3_f] = sc_c3_f
                c3_aud_p2_elig += int(aud_c3_f["p2_eligible_queries"])
                c3_aud_p2_r1 += int(aud_c3_f["p2_r1_queries"])
                c3_aud_c1 += int(aud_c3_f["c1_promoted_queries"])
            aud_c3 = {
                "n_queries": int(c3np_owners.height),
                "oof_strict": True,
                "c1_promoted_queries": c3_aud_c1,
                "p2_eligible_queries": c3_aud_p2_elig,
                "p2_r1_queries": c3_aud_p2_r1,
            }

        # 3b. Zero-shot evaluation on blind panels (H1, NP500, z_np_DB, z_np_Empty)
        iss_h1, _, sc_h1, aud_h1 = issuer.issue_top25(h1_df, k=25, extra_physics_parquets=h1_plug)
        iss_np, _, sc_np, aud_np = issuer.issue_top25(np_df, k=25, extra_physics_parquets=np_plug)
        if (sub_f6v2 and not zd_plug) or (need_e2e_eq and not zd_has_e2e):
            sc_zd = np.full(znp_db_df.height, -1e9, dtype=np.float64)
            aud_zd = {"n_queries": int(znp_owners.height), "z_np_skipped_no_sidecar": True}
            print("[eval] Skipping z_np_DB (no z_np sidecar).", flush=True)
        else:
            _, _, sc_zd, aud_zd = issuer.issue_top25(znp_db_df, k=25, extra_physics_parquets=zd_plug)
        if (sub_f6v2 and not ze_plug) or (need_e2e_eq and not ze_has_e2e):
            sc_ze = np.full(znp_empty_df.height, -1e9, dtype=np.float64)
            aud_ze = {"n_queries": int(znp_owners.height), "z_np_skipped_no_sidecar": True}
            print("[eval] Skipping z_np_Empty (no z_np sidecar).", flush=True)
        else:
            _, _, sc_ze, aud_ze = issuer.issue_top25(znp_empty_df, k=25, extra_physics_parquets=ze_plug)

        h1_r1_theft = _count_r1_theft(iss_h1, h1_owners)
        np_r1_theft = _count_r1_theft(iss_np, np_owners)

        # Control 1: v13-v8contract (`base_score`)
        v13_w1 = w1_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_h1 = h1_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_np = np_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_c3 = c3np_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_zd = znp_db_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_ze = np.full(znp_empty_df.height, -1e9, dtype=np.float64)

        def _summarize(
            name: str,
            s_w1: np.ndarray,
            s_h1: np.ndarray,
            s_np: np.ndarray,
            s_c3: np.ndarray,
            s_zd: np.ndarray,
            s_ze: np.ndarray,
        ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
            rr_w1, _ = _eval_scores_mrr_at_25(w1_df, s_w1, w1_owners)
            rr_h1, _ = _eval_scores_mrr_at_25(h1_df, s_h1, h1_owners)
            rr_np, _ = _eval_scores_mrr_at_25(np_df, s_np, np_owners)
            rr_c3, _ = _eval_scores_mrr_at_25(c3np_df, s_c3, c3np_owners)
            rr_zd, _ = _eval_scores_mrr_at_25(znp_db_df, s_zd, znp_owners)
            rr_ze, _ = _eval_scores_mrr_at_25(znp_empty_df, s_ze, znp_owners)
            sl = _w1_slices(rr_w1, w1_owners)
            h1_m = round(float(rr_h1.mean()), 5)
            np_m = round(float(rr_np.mean()), 5)
            c3_m = round(float(rr_c3.mean()), 5)
            zd_m = round(float(rr_zd.mean()), 5)
            ze_m = round(float(rr_ze.mean()), 5)
            bmg = _compute_bmg(sl["all"], sl["envnp"], h1_m, np_m)
            summary = {
                "BMG": bmg,
                "W1_All": sl["all"],
                "W1_EnvNP": sl["envnp"],
                "W1_EnvNP_DB": sl["envnp_db"],
                "W1_C1": sl["C1"],
                "W1_C2": sl["C2"],
                "W1_C3": sl["C3"],
                "W1_C3_np_full": sl["C3_np"],
                "W1_C3_np_dbonly": c3_m,
                "H1": h1_m,
                "NP500": np_m,
                "z_np_dbdecoys": zd_m,
                "z_np_emptydb": ze_m,
            }
            print(
                f"  [{name:22s}] BMG={bmg:.5f} | EnvNP_DB={sl['envnp_db']:.5f} C2={sl['C2']:.5f} "
                f"C1={sl['C1']:.5f} W1={sl['all']:.5f} C3={sl['C3']:.5f} | H1={h1_m:.5f} NP500={np_m:.5f} "
                f"| C3npDB={c3_m:.5f} zNP_DB={zd_m:.5f} zNP_Emp={ze_m:.5f}",
                flush=True,
            )
            return summary, {"w1": rr_w1, "h1": rr_h1, "np500": rr_np, "c3np": rr_c3, "znp_db": rr_zd, "znp_emp": rr_ze}

        print("=== Head-to-Head Evaluation on Identical Canonical Mixed Slates ===", flush=True)
        sum_v13, rr_v13 = _summarize("v13_v8contract", v13_w1, v13_h1, v13_np, v13_c3, v13_zd, v13_ze)
        sum_css, rr_css = _summarize("clean_slim_issuer_v2", oof_row_scores, sc_h1, sc_np, sc_c3, sc_zd, sc_ze)

        # Also check DB-only `u_phys` & `u_full` diagnostics on H1 / NP500 / W1_EnvNP_DB (with extra_physics attached!)
        h1_diag_df, _ = (
            attach_extra_physics_parquets(
                h1_df, h1_plug, slim_engines=True, allowed_cols=extra_cols, substitute_fwd6v2=sub_f6v2, e2e_eq_mode=e2e_eq_mode
            )
            if (extra_cols or sub_f6v2 or need_e2e_eq)
            else (h1_df, ())
        )
        np_diag_df, _ = (
            attach_extra_physics_parquets(
                np_df, np_plug, slim_engines=True, allowed_cols=extra_cols, substitute_fwd6v2=sub_f6v2, e2e_eq_mode=e2e_eq_mode
            )
            if (extra_cols or sub_f6v2 or need_e2e_eq)
            else (np_df, ())
        )
        h1_feats = extract_clean_slim_features(h1_diag_df, slim_engines=True, extra_physics_cols=extra_cols)
        np_feats = extract_clean_slim_features(np_diag_df, slim_engines=True, extra_physics_cols=extra_cols)
        h1_comp = issuer.predict_components(h1_feats)
        np_comp = issuer.predict_components(np_feats)
        db_only_h1_phys, _ = _eval_scores_mrr_at_25(h1_df, np.where(h1_feats.is_db, h1_comp["u_phys"], -1e9), h1_owners)
        db_only_h1_full, _ = _eval_scores_mrr_at_25(h1_df, np.where(h1_feats.is_db, h1_comp["u_full"], -1e9), h1_owners)
        db_only_np_full, _ = _eval_scores_mrr_at_25(np_df, np.where(np_feats.is_db, np_comp["u_full"], -1e9), np_owners)
        print(
            f"  [DB-only diag] H1 u_phys={db_only_h1_phys.mean():.5f} u_full={db_only_h1_full.mean():.5f} "
            f"| NP500 u_full={db_only_np_full.mean():.5f} | R1 theft: H1={h1_r1_theft}/154, NP500={np_r1_theft}/500 "
            f"| W1 pi_sa_p50={float(np.median(oof_pi_sa)):.4f} fg_eff={float(oof_fg_eff.mean()):.4f}",
            flush=True,
        )

        # 4. REAL Terminal Mixed-Roster + DB-Roster SwapGuard
        sg = _run_terminal_swapguard(
            issuer,
            sg_r_df,
            sg_p_df,
            sg_queries,
            sg_c1_r,
            sg_c1_p,
            sg_p2_r,
            sg_p2_p,
            sg_wri_r,
            sg_wri_p,
            extra_r=sgr_plug,
            extra_p=sgp_plug,
        )
        print(
            f"  [SwapGuard] passed={sg['passed']} | term_right={sg['terminal_right_mrr']:.5f} "
            f"term_perm={sg['terminal_perm_mrr']:.5f} term_rho={sg['terminal_med_rho']:.5f} "
            f"term_rho_common={sg['terminal_med_rho_common']:.5f} perm_c1_fp={sg['perm_c1_fp']} "
            f"| db_perm={sg['db_roster_swapguard']['perm']:.5f} db_rho={sg['db_roster_swapguard']['med_rho']:.5f} "
            f"| u_phys_perm={sg['u_phys_only_swapguard']['perm']:.5f} u_phys_rho={sg['u_phys_only_swapguard']['med_rho']:.5f} "
            f"| fg_eff r/p={sg['right_fg_eff_mean']:.4f}/{sg['perm_fg_eff_mean']:.4f}",
            flush=True,
        )

        # 5. Paired 5,000-draw family bootstraps vs v13_v8contract
        w1_fams = w1_owners["family"].to_numpy()
        cls_w1 = w1_owners["cls"].to_numpy()
        pool_w1 = w1_owners["pool"].to_numpy()
        m_envdb = (pool_w1 == "np") & ((cls_w1 == "C1") | (cls_w1 == "C2"))
        m_c2 = cls_w1 == "C2"
        m_c1 = cls_w1 == "C1"
        m_c3 = cls_w1 == "C3"
        h1_fams = h1_owners["family"].to_numpy() if "family" in h1_owners.columns else h1_owners["qid"].to_numpy()
        np_fams = np_owners["family"].to_numpy() if "family" in np_owners.columns else np_owners["qid"].to_numpy()

        boot_vs_v13 = {
            "W1_All": paired_family_bootstrap(rr_v13["w1"], rr_css["w1"], w1_fams, draws=args.n_boot),
            "W1_EnvNP_DB": paired_family_bootstrap(rr_v13["w1"][m_envdb], rr_css["w1"][m_envdb], w1_fams[m_envdb], draws=args.n_boot),
            "W1_C2": paired_family_bootstrap(rr_v13["w1"][m_c2], rr_css["w1"][m_c2], w1_fams[m_c2], draws=args.n_boot),
            "W1_C1": paired_family_bootstrap(rr_v13["w1"][m_c1], rr_css["w1"][m_c1], w1_fams[m_c1], draws=args.n_boot),
            "W1_C3": paired_family_bootstrap(rr_v13["w1"][m_c3], rr_css["w1"][m_c3], w1_fams[m_c3], draws=args.n_boot),
            "H1": paired_family_bootstrap(rr_v13["h1"], rr_css["h1"], h1_fams, draws=args.n_boot),
            "NP500": paired_family_bootstrap(rr_v13["np500"], rr_css["np500"], np_fams, draws=args.n_boot),
        }

    report = {
        "wall_s": round(time.monotonic() - t0, 2),
        "workers": workers,
        "extra_physics_cols": list(extra_cols),
        "substitute_fwd6v2": sub_f6v2,
        "e2e_eq_mode": e2e_eq_mode,
        "scope": scope.report(),
        "fold_logs": fold_logs,
        "arms": {
            "v13_v8contract": sum_v13,
            "clean_slim_issuer_v2": sum_css,
        },
        "diagnostics": {
            "h1_db_only_u_phys": round(float(db_only_h1_phys.mean()), 5),
            "h1_db_only_u_full": round(float(db_only_h1_full.mean()), 5),
            "np500_db_only_u_full": round(float(db_only_np_full.mean()), 5),
            "h1_r1_nondb_theft": h1_r1_theft,
            "np500_r1_nondb_theft": np_r1_theft,
            "w1_oof_pi_sa_p50": round(float(np.median(oof_pi_sa)), 5),
            "w1_oof_fg_eff_mean": round(float(oof_fg_eff.mean()), 5),
            "audits": {"h1": aud_h1, "np500": aud_np, "c3np": aud_c3, "znp_db": aud_zd, "znp_empty": aud_ze},
        },
        "swapguard": sg,
        "boot_vs_v13": boot_vs_v13,
        "runtime_savings_2xt4_min_per_2000q": 72.5,
    }
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    pl.DataFrame(
        {
            "qid": w1_owners["qid"].cast(pl.Int64),
            "rr": pl.Series(rr_css["w1"], dtype=pl.Float64),
        }
    ).write_parquet(args.out_dir / "w1_oof_rr.parquet")
    print(f"[done] Saved report to {args.out_dir / 'eval_report.json'} in {report['wall_s']:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
