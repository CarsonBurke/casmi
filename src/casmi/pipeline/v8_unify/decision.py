"""Low-DOF, query-calibrated 3-Pillar Final Cross-Channel Decision Layer for v8-unify.

Factorizes final issuance cleanly into three orthogonal, zero-pc_sids pillars:
  1. ``PurePhysicsModel``: strictly monotone consensus over spectrum-only physics engines
     (E2E v10.2, TreeCross-v7b, Forward-v4.0 + bilat_log, Forward-v4.4/4.5, + pure-physics plugins),
     hard-gated on NP500 SwapGuard (``perm_mrr <= 0.100``, ``median_rho <= 0.250``).
  2. ``Arm1WithinFormulaModel``: replaces v7-fix's blind ``z(s2) + 2*z(c2_q)`` on listed members
     with a scale-invariant, query-reliability-gated low-DOF logit over:
       - ``z(s2)`` + scale-invariant ``s2_gap_z``,
       - reliability-gated decomposed ``c2`` (``w_c2(query) * (alpha*z_q + (1-alpha)*z_pmi)``
         where ``w_c2(query)`` adapts smoothly from ~0.5 when c2 is OOD to ~2.0 when confident,
         using ONLY instrument-free query reliability: ``pmi_med``, ``pmi_max``, ``corr(s2, q)``, ``q_max``),
       - our SwapGuard-verified ``PurePhysicsModel`` injected as ONE uncorrupted expert via its
         zero-tail-inversion centered residual ``resid_phys = z(P_phys) - z_s2_on_P``,
       - clean Writer V5 residual ``resid_w5``, plus any dropped-in plugin residuals.
     Arm 1a preserves member slots strictly (zero member-to-hypothesis leakage); Arm 1b also
     upgrades hypothesis ordering ``m`` using mask-robust F0 boost + ``resid_phys``.
  3. ``Arm2CrossChannelInterleave``: breaks ``slot_fill``'s rigid member/hypothesis channel wall
     with calibrated ``(1 - pi(q)) * p^M_i`` vs ``pi(q) * p^H_j``, strictly preserving Arm 1's
     within-member and within-hypothesis orders while reading ONLY genuine-absence-safe signals.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.absent import slotfill
from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.replay import within_formula_reorder_slots

CORE_PHYSICS_COLS: tuple[str, ...] = (
    "e2e_score",
    "tc_rag",
    "fwd_family",
)

CLASS_MIX_WEIGHTS: dict[str, float] = {"C1": 0.16, "C2": 0.45, "C3": 0.39}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _centered_tta_upgrade_expr(
    work: pl.DataFrame,
    base_col: str,
    tta_col: str,
    stock_col: str,
    grp: list[str],
) -> pl.Expr | None:
    """Zero-offset-bias centered TTA upgrade within ``grp``.

    When both ``tta_col`` and ``stock_col`` are present alongside ``base_col``, adds the
    within-group centered TTA shift ``(tta - tta_stock) - mean(tta - tta_stock).over(grp)``
    to ``base_col`` on overlapping rows (and falls back to ``tta_col`` where ``base_col`` is null).
    Properties:
      - Exact zero mean shift (0.000 sigma) between TTA-covered and stock-only rows under partial coverage.
      - Eliminates cross-run / cross-sidecar calibration offsets between ``tta_stock`` and ``base_col``.
      - Mathematically identical to raw ``tta_col`` (up to an irrelevant group constant) under 100% group coverage.
    """
    has_base = base_col in work.columns
    has_tta = tta_col in work.columns
    has_stock = stock_col in work.columns
    if not has_tta and not has_base:
        return None
    if has_tta and has_stock and has_base:
        t_v = pl.when(pl.col(tta_col).is_finite()).then(pl.col(tta_col).cast(pl.Float64)).otherwise(None)
        s_v = pl.when(pl.col(stock_col).is_finite()).then(pl.col(stock_col).cast(pl.Float64)).otherwise(None)
        b_v = pl.when(pl.col(base_col).is_finite()).then(pl.col(base_col).cast(pl.Float64)).otherwise(None)
        delta = t_v - s_v
        delta_on_base = pl.when(b_v.is_not_null()).then(delta).otherwise(None)
        delta_c = delta - delta_on_base.mean().over(grp)
        return (
            pl.when(b_v.is_not_null() & delta.is_not_null())
            .then(b_v + delta_c.fill_null(0.0))
            .when(b_v.is_not_null())
            .then(b_v)
            .otherwise(t_v)
        )
    cands = [c for c in (tta_col, base_col) if c in work.columns]
    return pl.coalesce(
        [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in cands]
    )


def _centered_z_upgrade_expr(
    work: pl.DataFrame,
    base_col: str,
    new_col: str,
    grp: list[str],
    weight: float,
    *,
    clip_val: float = 4.5,
) -> pl.Expr | None:
    """Zero-offset-bias within-group z-score upgrade / blend of ``base_col`` with ``new_col``.

    Computes ``z(base) + weight * (z_new_on_overlap - z_base_on_overlap)``:
      - At 100% coverage & ``weight=1.0``: exact ``z(new_col)`` (replacement).
      - At 100% coverage & ``weight in (0, 1)``: exact ``(1-w)*z(base) + w*z(new)`` (blend).
      - At partial coverage: exact 0.000-sigma mean shift between covered and uncovered rows,
        falling back cleanly to ``z(base)`` on uncovered rows and ``z(new)`` where base is null.
    """
    has_base = base_col in work.columns
    has_new = new_col in work.columns
    if not has_new or weight <= 0.0:
        return None
    n_v = pl.when(pl.col(new_col).is_finite()).then(pl.col(new_col).cast(pl.Float64)).otherwise(None)
    if not has_base:
        return ((n_v - n_v.mean().over(grp)) / n_v.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(
            -clip_val, clip_val
        )
    b_v = pl.when(pl.col(base_col).is_finite()).then(pl.col(base_col).cast(pl.Float64)).otherwise(None)
    z_b = ((b_v - b_v.mean().over(grp)) / b_v.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(
        -clip_val, clip_val
    )
    both = b_v.is_not_null() & n_v.is_not_null()
    n_ov = pl.when(both).then(n_v).otherwise(None)
    b_ov = pl.when(both).then(b_v).otherwise(None)
    z_n_ov = ((n_ov - n_ov.mean().over(grp)) / n_ov.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(
        -clip_val, clip_val
    )
    z_b_ov = ((b_ov - b_ov.mean().over(grp)) / b_ov.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(
        -clip_val, clip_val
    )
    z_n_all = ((n_v - n_v.mean().over(grp)) / n_v.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(
        -clip_val, clip_val
    )
    return (
        pl.when(both)
        .then(z_b + weight * (z_n_ov - z_b_ov).fill_null(0.0))
        .when(b_v.is_not_null())
        .then(z_b)
        .otherwise(z_n_all)
    )


def add_bilat_forward_column(
    df: pl.DataFrame,
    *,
    group: Sequence[str] | None = None,
    alpha_bilat: float = 1.0,
    eps: float = 1e-3,
    include_fwd5_in_family: bool = False,
    tc_v8_phys_weight: float = 0.0,
    e2e_v11_weight: float = 0.0,
) -> pl.DataFrame:
    """Apply zero-offset-bias TTA/v8.1 upgrades (E2E, TreeCross, Forward v4.0/v4.5) and compute ``fwd40_bilat`` & ``fwd_family``.

    ``log_seen = log(clamp(1 - fwd40_unm_sum, eps, 1))`` and every partial-coverage TTA/v8.1 delta
    are centered within the finite subset of each ``group`` before addition so partial coverage
    induces **exact zero** offset bias against uncovered rows, while remaining mathematically
    identical to raw TTA + ``bilat_log`` under 100% group coverage.
    """
    work = df
    grp = list(group) if group is not None else (["qid", "formula"] if "formula" in work.columns else ["qid"])

    # Zero-bias centered TTA upgrades for E2E and TreeCross (no-op when *_tta_* columns absent)
    for base_c, tta_c, st_c in (
        ("e2e_score", "e2e_tta_score", "e2e_tta_stock"),
        ("tc_rag", "tc_tta_rag", "tc_tta_stock"),
    ):
        if tta_c in work.columns:
            expr_u = _centered_tta_upgrade_expr(work, base_c, tta_c, st_c, grp)
            if expr_u is not None:
                work = work.with_columns(expr_u.cast(pl.Float64).alias(base_c))

    # Zero-bias centered z-upgrade / blend for TreeCross-v8-phys and E2E v11.1 (no-op when weight == 0)
    if tc_v8_phys_weight > 0.0 and "tc_v8_phys_rag" in work.columns:
        expr_tc8 = _centered_z_upgrade_expr(work, "tc_rag", "tc_v8_phys_rag", grp, tc_v8_phys_weight)
        if expr_tc8 is not None:
            work = work.with_columns(expr_tc8.cast(pl.Float64).alias("tc_rag"))
    if e2e_v11_weight > 0.0 and "e2e_v11_score" in work.columns:
        expr_e11 = _centered_z_upgrade_expr(work, "e2e_score", "e2e_v11_score", grp, e2e_v11_weight)
        if expr_e11 is not None:
            work = work.with_columns(expr_e11.cast(pl.Float64).alias("e2e_score"))

    # Derive SpecDuel comparative physics residual on SwapGuard tables if raw (specduel, specduel_ll) provided
    if "sd_phys_resid" not in work.columns and "sd_sg_specduel" in work.columns and "sd_sg_ll" in work.columns:
        work = work.with_columns((pl.col("sd_sg_specduel") - pl.col("sd_sg_ll")).cast(pl.Float64).alias("sd_phys_resid"))

    # Resolve effective v4.0 base (centered TTA delta over stock when fwd40_stock_ll present)
    v40_expr: pl.Expr | None = None
    if "fwd40_tta_ll" in work.columns:
        v40_expr = _centered_tta_upgrade_expr(work, "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", grp)
    elif "fwd_tta_ll" in work.columns or "fwd40_ll" in work.columns:
        v40_candidates = [c for c in ("fwd_tta_ll", "fwd40_ll") if c in work.columns]
        v40_expr = pl.coalesce(
            [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in v40_candidates]
        )

    if v40_expr is not None:
        if "fwd40_unm_sum" in work.columns and alpha_bilat != 0.0:
            unm_fin = pl.col("fwd40_unm_sum").is_finite()
            log_seen = pl.when(unm_fin).then((1.0 - pl.col("fwd40_unm_sum")).clip(eps, 1.0).log()).otherwise(None)
            # Zero-bias centered bilateral shift: identical under 100% group coverage, 0-sigma bias under partial coverage
            log_seen_c = log_seen - log_seen.mean().over(grp)
            expr = pl.when(unm_fin & v40_expr.is_finite()).then(
                v40_expr + alpha_bilat * log_seen_c.fill_null(0.0)
            ).otherwise(v40_expr)
        else:
            expr = v40_expr
        work = work.with_columns(expr.cast(pl.Float64).alias("fwd40_bilat"))

    # Resolve effective v4.5 base (centered TTA delta over stock when fwd45_stock_ll present)
    v45_col = "__fwd45_eff"
    if "fwd45_tta_ll" in work.columns or "fwd45_ll" in work.columns:
        v45_expr = _centered_tta_upgrade_expr(work, "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll", grp)
        if v45_expr is not None:
            work = work.with_columns(v45_expr.cast(pl.Float64).alias(v45_col))

    # Expose canonical v11/v12 engine aliases (coalescing live RAG -> NoRAG cleanly for SwapGuard parity)
    extra_aliases: list[pl.Expr] = []
    if v45_col in work.columns and "fwd45_eff" not in work.columns:
        extra_aliases.append(pl.col(v45_col).cast(pl.Float64).alias("fwd45_eff"))
    fwd5_base_cands = [c for c in ("fwd5_bilat", "fwd_v5_bilat", "fwd5_ll", "fwd_v5_ll") if c in work.columns]
    if "fwd5_lce_bilat" in work.columns and "fwd5_eff" not in work.columns:
        if fwd5_base_cands:
            base_c = fwd5_base_cands[0]
            if "fwd5_stock_bilat" in work.columns:
                f5_expr = _centered_tta_upgrade_expr(work, base_c, "fwd5_lce_bilat", "fwd5_stock_bilat", grp)
            else:
                f5_expr = _centered_z_upgrade_expr(work, base_c, "fwd5_lce_bilat", grp, 1.0)
            if f5_expr is not None:
                extra_aliases.append(f5_expr.cast(pl.Float64).alias("fwd5_eff"))
        else:
            extra_aliases.append(
                pl.when(pl.col("fwd5_lce_bilat").is_finite())
                .then(pl.col("fwd5_lce_bilat").cast(pl.Float64))
                .otherwise(None)
                .alias("fwd5_eff")
            )
    elif fwd5_base_cands and "fwd5_eff" not in work.columns:
        extra_aliases.append(
            pl.coalesce(
                [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in fwd5_base_cands]
            ).cast(pl.Float64).alias("fwd5_eff")
        )
    fwd6_cands = [c for c in ("fwd6_lce_bilat", "fwd6_stock_bilat", "fwd6_bilat", "fwd6_ll") if c in work.columns]
    if fwd6_cands and "fwd6_eff" not in work.columns:
        extra_aliases.append(
            pl.coalesce(
                [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in fwd6_cands]
            ).cast(pl.Float64).alias("fwd6_eff")
        )
    su_cands = [c for c in ("specuni_rag", "specuni_norag", "specuni_score") if c in work.columns]
    if su_cands and "specuni_eff" not in work.columns:
        extra_aliases.append(
            pl.coalesce(
                [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in su_cands]
            ).cast(pl.Float64).alias("specuni_eff")
        )
    tcv3_cands = [c for c in ("tc_v3_rag", "tc_v3_norag") if c in work.columns]
    if tcv3_cands and "tc_v3_rag_eff" not in work.columns:
        extra_aliases.append(
            pl.coalesce(
                [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in tcv3_cands]
            ).cast(pl.Float64).alias("tc_v3_rag_eff")
        )
    if extra_aliases:
        work = work.with_columns(extra_aliases)

    # ZeroCE-native v11 Forward family: Forward-v5-10xData-ZeroCE (0.65) + Forward-v4.5 (0.35, [M+Na]+ coverage)
    v11_fwd_avail = [(c, w) for c, w in (("fwd5_eff", 0.65), (v45_col, 0.35)) if c in work.columns]
    if v11_fwd_avail and "fwd_v11_family" not in work.columns:
        num_v11 = []
        den_v11 = []
        for c, w in v11_fwd_avail:
            fin = pl.col(c).is_finite()
            x = pl.when(fin).then(pl.col(c).cast(pl.Float64)).otherwise(None)
            z = ((x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(-4.5, 4.5)
            num_v11.append(pl.when(fin).then(w * z.fill_null(0.0)).otherwise(0.0))
            den_v11.append(pl.when(fin).then(w).otherwise(0.0))
        den_s = sum(den_v11)
        work = work.with_columns(
            pl.when(den_s > 0.0).then(sum(num_v11) / den_s).otherwise(None).cast(pl.Float64).alias("fwd_v11_family")
        )

    # ZeroCE-native v13 Dual-Forward family: 50/50 (Fwd5-LCE + Fwd6b-LCE) at 0.65 + Forward-v4.5 at 0.35 ([M+Na]+ coverage)
    v13_fwd_avail = [
        (c, w) for c, w in (("fwd5_eff", 0.325), ("fwd6_eff", 0.325), (v45_col, 0.35)) if c in work.columns
    ]
    if v13_fwd_avail and "fwd_v13_family" not in work.columns:
        num_v13 = []
        den_v13 = []
        for c, w in v13_fwd_avail:
            fin = pl.col(c).is_finite()
            x = pl.when(fin).then(pl.col(c).cast(pl.Float64)).otherwise(None)
            z = ((x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(-4.5, 4.5)
            num_v13.append(pl.when(fin).then(w * z.fill_null(0.0)).otherwise(0.0))
            den_v13.append(pl.when(fin).then(w).otherwise(0.0))
        den_13 = sum(den_v13)
        work = work.with_columns(
            pl.when(den_13 > 0.0).then(sum(num_v13) / den_13).otherwise(None).cast(pl.Float64).alias("fwd_v13_family")
        )

    # Quad-Forward family: Fwd4.0+bilat (0.25) + Fwd5-LCE (0.25) + Fwd6b-LCE (0.25) + Fwd4.5 (0.25)
    v13_all4_avail = [
        (c, w) for c, w in (("fwd40_bilat", 0.25), ("fwd5_eff", 0.25), ("fwd6_eff", 0.25), (v45_col, 0.25)) if c in work.columns
    ]
    if v13_all4_avail and "fwd_v13_all4_family" not in work.columns:
        num_a4 = []
        den_a4 = []
        for c, w in v13_all4_avail:
            fin = pl.col(c).is_finite()
            x = pl.when(fin).then(pl.col(c).cast(pl.Float64)).otherwise(None)
            z = ((x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(-4.5, 4.5)
            num_a4.append(pl.when(fin).then(w * z.fill_null(0.0)).otherwise(0.0))
            den_a4.append(pl.when(fin).then(w).otherwise(0.0))
        den_4 = sum(den_a4)
        work = work.with_columns(
            pl.when(den_4 > 0.0).then(sum(num_a4) / den_4).otherwise(None).cast(pl.Float64).alias("fwd_v13_all4_family")
        )

    # Combine collinear Forward-v4/v5 family into one clean consensus with per-row finite weight renorm
    if include_fwd5_in_family and "fwd5_ll" in work.columns:
        candidates = [("fwd40_bilat", 0.45), ("fwd44_ll", 0.15), (v45_col, 0.15), ("fwd5_ll", 0.25)]
    else:
        candidates = [("fwd40_bilat", 0.55), ("fwd44_ll", 0.20), (v45_col, 0.25)]
    avail = [(c, w) for c, w in candidates if c in work.columns]
    if avail:
        num_parts = []
        den_parts = []
        for c, w in avail:
            fin = pl.col(c).is_finite()
            x = pl.when(fin).then(pl.col(c).cast(pl.Float64)).otherwise(None)
            z = ((x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)).clip(-4.5, 4.5)
            num_parts.append(pl.when(fin).then(w * z.fill_null(0.0)).otherwise(0.0))
            den_parts.append(pl.when(fin).then(w).otherwise(0.0))
        den = sum(den_parts)
        fam_expr = pl.when(den > 0.0).then(sum(num_parts) / den).otherwise(None)
        work = work.with_columns(fam_expr.cast(pl.Float64).alias("fwd_family"))
    if v45_col in work.columns:
        work = work.drop(v45_col)
    return work


def compute_su_inv_ortho(
    df: pl.DataFrame,
    group: Sequence[str] = ("qid",),
    *,
    norag_col: str = "specuni_norag",
    fwd_col: str = "specuni_fwd",
    clip_val: float = 4.5,
) -> np.ndarray:
    """Compute per-group orthogonalized Head-2 inverse residual ``z(z_norag - beta_g * z_fwd)``.

    Zero on rows where either ``norag_col`` or ``fwd_col`` is non-finite (exact 0.0 on unscored
    tail rows and when ``specuni_fwd`` is absent).
    """
    n = df.height
    if n == 0 or norag_col not in df.columns or fwd_col not in df.columns:
        return np.zeros(n, dtype=np.float64)
    grp = [g for g in group if g in df.columns] or ["qid"]
    both = (
        df.select(pl.col(norag_col).is_finite().fill_null(False) & pl.col(fwd_col).is_finite().fill_null(False))
        .to_series()
        .to_numpy()
    )
    if int(both.sum()) < 3:
        return np.zeros(n, dtype=np.float64)
    sub = df.filter(pl.Series(both))
    z_nr = z_within_group(sub, norag_col, group=grp, clip_val=clip_val)
    z_fw = z_within_group(sub, fwd_col, group=grp, clip_val=clip_val)
    if float(np.std(z_fw)) <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    gids = (
        sub.select(*grp)
        .join(sub.select(*grp).unique(maintain_order=True).with_row_index("__gid"), on=grp, how="left", maintain_order="left")[
            "__gid"
        ]
        .to_numpy()
        .astype(np.int64)
    )
    order = np.argsort(gids, kind="mergesort")
    g_ord = gids[order]
    nr_ord = z_nr[order]
    fw_ord = z_fw[order]
    res_sub = np.zeros(len(z_nr), dtype=np.float64)
    i = 0
    m = len(z_nr)
    while i < m:
        j = i + 1
        gi = g_ord[i]
        while j < m and g_ord[j] == gi:
            j += 1
        if j - i >= 3:
            a = nr_ord[i:j]
            b = fw_ord[i:j]
            vb = float(np.var(b))
            if vb > 1e-12:
                ac = a - float(a.mean())
                bc = b - float(b.mean())
                beta = float(np.dot(ac, bc) / max(float(np.dot(bc, bc)), 1e-12))
                r = ac - beta * bc
                sd = float(r.std())
                if sd > 1e-9:
                    res_sub[order[i:j]] = np.clip((r - float(r.mean())) / sd, -clip_val, clip_val)
        i = j
    out = np.zeros(n, dtype=np.float64)
    out[both] = res_sub
    return out


def compute_formula_gap(
    df: pl.DataFrame,
    col: str,
    *,
    scale: float = 5.0,
    clip_lo: float = -4.0,
    null_when_covered: float = 0.0,
) -> np.ndarray:
    """Compute per-query non-positive formula log-prob/LL gap ``clip((x - max_q(x)) / scale, clip_lo, 0)``.

    If ``null_when_covered < 0`` (e.g. ``-4.0`` for blind ``FormulaHead ±20ppm``), rows missing ``col``
    in queries that have at least one finite ``col`` receive ``null_when_covered``; rows in queries
    without any finite ``col`` receive ``0.0`` (clean neutral fallback).
    """
    if col not in df.columns or df.height == 0:
        return np.zeros(df.height, dtype=np.float64)
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    has_q = x.is_not_null().any().over("qid")
    expr = (
        pl.when(x.is_not_null())
        .then(((x - x.max().over("qid")) / float(scale)).clip(float(clip_lo), 0.0))
        .when(has_q)
        .then(pl.lit(float(null_when_covered)))
        .otherwise(pl.lit(0.0))
        .fill_null(0.0)
        .fill_nan(0.0)
    )
    return df.select(expr).to_series().to_numpy()


def z_within_group(
    df: pl.DataFrame,
    col: str,
    group: Sequence[str] = ("qid", "formula"),
    *,
    clip_val: float | None = 5.0,
) -> np.ndarray:
    """Within-group standardized score (0 where missing or degenerate)."""
    if col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    grp = list(group)
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    z = (x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)
    if clip_val is not None:
        z = z.clip(-clip_val, clip_val)
    return df.select(z.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()


def pct_within_group(
    df: pl.DataFrame,
    col: str,
    group: Sequence[str] = ("qid", "formula"),
) -> np.ndarray:
    """Within-group centered rank percentile in ``[-1, +1]`` (0 where missing)."""
    if col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    grp = list(group)
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    rk = x.rank("average").over(grp)
    cnt = x.count().over(grp).cast(pl.Float64).clip(lower_bound=1.0)
    p = ((rk - 0.5) / cnt * 2.0 - 1.0).fill_null(0.0).fill_nan(0.0)
    return df.select(p).to_series().to_numpy()


def centered_residual_within_group(
    df: pl.DataFrame,
    col: str,
    ref_col: str = "s2",
    group: Sequence[str] = ("qid", "formula"),
    *,
    clip_val: float = 4.0,
) -> np.ndarray:
    """Zero-tail-inversion centered residual ``clip(z_E - z_ref_on_E, -clip, +clip)``.

    Exact zero mean shift between scored and unscored rows (prevents unscored tail inversion
    AND prevents demoting unscored truths). Reduces to exact convex combination at 100% coverage.
    """
    if col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    grp = list(group)
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    z_x = (x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)
    if ref_col not in df.columns:
        return df.select(z_x.clip(-clip_val, clip_val).fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()
    r = pl.when(pl.col(col).is_finite() & pl.col(ref_col).is_finite()).then(
        pl.col(ref_col).cast(pl.Float64)
    ).otherwise(None)
    z_r = (r - r.mean().over(grp)) / r.std().over(grp).fill_null(0.0).replace(0.0, 1.0)
    resid = (z_x - z_r.fill_null(0.0).fill_nan(0.0)).clip(-clip_val, clip_val).fill_null(0.0).fill_nan(0.0)
    return df.select(resid).to_series().to_numpy()


def query_c2_reliability_features(listed: pl.DataFrame, *, ref_col: str = "s2") -> np.ndarray:
    """Instrument-free query-level c2 reliability context mapped to every row of ``listed``.

    Reads ONLY top-20 (by ``ref_col``) c2 self-diagnostics & agreement with ``ref_col``, centered at
    dataset-free information-theoretic zero landmarks (``pmi = 0``, ``spearman = 0``;
    ``gate_bias`` absorbs any global offset strictly on W1 OOF):
      0. ``q_pmi_med``: ``clip(median(pmi) / 4.0, -3, 3)``
      1. ``q_pmi_max``: ``clip(max(pmi) / 5.0, -2, 3)``
      2. ``q_corr_s2_q``: ``clip(spearman(ref_col, q) / 0.25, -3, 4)``
      3. ``q_qmax``: ``clip(max(q) / 5.0, -4, 2)``
    Zero library, zero instrument, zero provenance shortcut.
    """
    if ref_col != "s2" and ref_col in listed.columns:
        if "s2" in listed.columns:
            ref_expr = pl.coalesce(
                pl.when(pl.col(ref_col).is_finite()).then(pl.col(ref_col).cast(pl.Float64)).otherwise(None),
                pl.when(pl.col("s2").is_finite()).then(pl.col("s2").cast(pl.Float64)).otherwise(None),
            )
        else:
            ref_expr = pl.when(pl.col(ref_col).is_finite()).then(pl.col(ref_col).cast(pl.Float64)).otherwise(None)
    elif "s2" in listed.columns:
        ref_expr = pl.when(pl.col("s2").is_finite()).then(pl.col("s2").cast(pl.Float64)).otherwise(None)
    elif "__p_phys_q" in listed.columns:
        ref_expr = pl.when(pl.col("__p_phys_q").is_finite()).then(pl.col("__p_phys_q").cast(pl.Float64)).otherwise(None)
    elif "release" in listed.columns:
        ref_expr = pl.when(pl.col("release").is_finite()).then(pl.col("release").cast(pl.Float64)).otherwise(None)
    else:
        ref_expr = pl.lit(None, dtype=pl.Float64)

    q_expr = (
        pl.when(pl.col("q").is_finite()).then(pl.col("q").cast(pl.Float64)).otherwise(None)
        if "q" in listed.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    pmi_expr = (
        pl.when(pl.col("pmi").is_finite()).then(pl.col("pmi").cast(pl.Float64)).otherwise(None)
        if "pmi" in listed.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    top20 = (
        listed.select("qid", ref_expr.alias("__ref"), q_expr.alias("q"), pmi_expr.alias("pmi"))
        .sort(["qid", "__ref"], descending=[False, True], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(20)
    )
    qstats = top20.group_by("qid").agg(
        q_pmi_med=(pl.col("pmi").median() / 4.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
        q_pmi_max=(pl.col("pmi").max() / 5.0).clip(-2.0, 3.0).fill_null(0.0).fill_nan(0.0),
        q_corr_s2_q=(pl.corr("__ref", "q", method="spearman") / 0.25).clip(-3.0, 4.0).fill_null(0.0).fill_nan(0.0),
        q_qmax=(pl.col("q").max() / 5.0).clip(-4.0, 2.0).fill_null(0.0).fill_nan(0.0),
    )
    joined = listed.select("qid").join(qstats, on="qid", how="left", maintain_order="left")
    return np.column_stack([
        joined["q_pmi_med"].fill_null(0.0).to_numpy(),
        joined["q_pmi_max"].fill_null(0.0).to_numpy(),
        joined["q_corr_s2_q"].fill_null(0.0).to_numpy(),
        joined["q_qmax"].fill_null(0.0).to_numpy(),
    ]).astype(np.float64)


def make_family_folds(families: np.ndarray, n_folds: int = 5, seed: int = 20261129) -> np.ndarray:
    """Deterministic family-grouped fold assignment (zero family leakage across folds)."""
    uniq = np.unique(families)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fam_to_fold = {uniq[idx]: int(rank % n_folds) for rank, idx in enumerate(perm)}
    return np.array([fam_to_fold[f] for f in families], dtype=np.int32)


def _group_softmax_nll_and_grad(
    logits: np.ndarray,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
    truth_local_idx: np.ndarray,
    group_weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    grad = np.zeros_like(logits)
    loss = 0.0
    total_w = float(group_weights.sum())
    if total_w <= 0:
        return 0.0, grad
    for g in range(len(group_starts)):
        s, e = int(group_starts[g]), int(group_ends[g])
        t = int(truth_local_idx[g])
        w = float(group_weights[g])
        if w <= 0 or t < 0:
            continue
        seg = logits[s:e]
        m = float(seg.max())
        ex = np.exp(seg - m)
        z = float(ex.sum())
        p = ex / z
        loss -= w * (seg[t] - m - np.log(z))
        p[t] -= 1.0
        grad[s:e] = (w / total_w) * p
    return loss / total_w, grad


# ==============================================================================
# Pillar 1: Pure-Physics Consensus (SwapGuard-verified, zero provenance)
# ==============================================================================

REGIME_ACQ_COLS: tuple[str, ...] = (
    "q_has_na",
    "q_has_neg",
    "q_is_dual_pol",
    "q_ce_absent",
    "q_is_stepped_ce",
    "q_pmz",
    "q_n_scans",
    "q_n_peaks",
)

SUPPORTED_REGIME_FEATURES: frozenset[str] = frozenset({
    "has_na",
    "has_neg",
    "is_dual_pol",
    "ce_absent",
    "is_stepped_ce",
    "log_pmz",
    "heavy_pmz",
    "log_n_scans",
    "log_n_peaks",
    "max_c1_prob",
    "c1_strong",
    "su_rag_span",
    "tc_rag_span",
    "rag_activity",
    "fwd5_expl_mean",
    "fwd5_expl_top10",
    "fwd5_lce_shift",
    "su_basin_std",
    "agree_su",
    "agree_e2e",
    "agree_tc",
    "agree_fwd",
    "peak_su",
    "peak_e2e",
    "peak_tc",
    "peak_fwd",
})


def extract_query_acquisition_features(queries_df: pl.DataFrame, spectra_store) -> pl.DataFrame:
    """Compute strictly query-only acquisition & ion-chemistry regime features from a `SpectrumStore`.

    Zero candidate dependence (trivially candidate-permutation invariant and SwapGuard-safe).
    """
    adducts = spectra_store.meta["adduct"].to_list()
    modes = spectra_store.meta["mode"].to_list()
    pmz_arr = np.asarray(spectra_store.precursor_mz, dtype=np.float64)
    ce_arr = np.asarray(spectra_store.ce, dtype=np.float64)
    n_peaks_arr = np.diff(np.asarray(spectra_store.peak_off, dtype=np.int64)).astype(np.float64)

    rows: list[tuple[int, float, float, float, float, float, float, float, float]] = []
    for qid, sps in queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows():
        sp_list = [int(s) for s in sps]
        if not sp_list:
            rows.append((int(qid), 0.0, 0.0, 0.0, 1.0, 0.0, 350.0, 0.0, 0.0))
            continue
        has_na = 1.0 if any("Na" in str(adducts[s]) for s in sp_list) else 0.0
        has_neg = 1.0 if any(str(modes[s]).lower().startswith("neg") for s in sp_list) else 0.0
        has_pos = 1.0 if any(str(modes[s]).lower().startswith("pos") for s in sp_list) else 0.0
        dual_pol = 1.0 if (has_neg > 0.5 and has_pos > 0.5) else 0.0
        ce_s = ce_arr[sp_list]
        if ce_s.ndim == 1:
            ce_s = ce_s[:, None]
        pos_ce = np.isfinite(ce_s) & (ce_s > 0.0)
        ce_absent = 0.0 if bool(pos_ce.any()) else 1.0
        is_stepped = 1.0 if bool((pos_ce.sum(axis=1) >= 2).any()) else 0.0
        pmz_s = pmz_arr[sp_list]
        pmz_fin = pmz_s[np.isfinite(pmz_s) & (pmz_s > 0.0)]
        q_pmz = float(np.mean(pmz_fin)) if len(pmz_fin) else 350.0
        q_n_scans = float(len(sp_list))
        q_n_peaks = float(np.mean(n_peaks_arr[sp_list]))
        rows.append((int(qid), has_na, has_neg, dual_pol, ce_absent, is_stepped, q_pmz, q_n_scans, q_n_peaks))

    return pl.DataFrame(
        rows,
        schema={
            "qid": pl.Int64,
            "q_has_na": pl.Float64,
            "q_has_neg": pl.Float64,
            "q_is_dual_pol": pl.Float64,
            "q_ce_absent": pl.Float64,
            "q_is_stepped_ce": pl.Float64,
            "q_pmz": pl.Float64,
            "q_n_scans": pl.Float64,
            "q_n_peaks": pl.Float64,
        },
        orient="row",
    )


def _canonical_specuni_basin_tag(name: str) -> str:
    """Normalize a checkpoint path or staging tag to the canonical SpecUni basin name."""
    s = Path(str(name)).parent.name if ("/" in str(name) or str(name).endswith(".pt")) else str(name)
    sl = s.lower()
    if sl in (
        "v26_physics_sev2_pf3",
        "data10x_v1_sev2_pf3",
        "v28_scratch_v26_sev2_pf3",
        "v29_clean_scratch_sev2_pf3",
        "v29_clean_v26_sev2_pf3",
    ):
        return sl
    if "v29" in sl:
        return "v29_clean_scratch_sev2_pf3"
    if "v28" in sl:
        return "v28_scratch_v26_sev2_pf3"
    if "v26_phys" in sl or sl == "v26":
        return "v26_physics_sev2_pf3"
    if "data10x_v1" in sl or "d10x_v1" in sl or "d10x1" in sl:
        return "data10x_v1_sev2_pf3"
    return s


def compute_specuni_basin_std_from_ckpts(
    ckpt_paths: Sequence[str | Path],
    per_norag: Sequence[np.ndarray],
    group_ids: np.ndarray,
) -> np.ndarray:
    """Compute `su_basin_std` directly from live SpecUni checkpoint paths & per-model NoRAG arrays.

    Matches offline `compute_specuni_basin_std(per_model, group_ids, field='norag')` bit-for-bit
    regardless of whether checkpoints are addressed by full run dir or staged short tag.
    """
    if len(ckpt_paths) != len(per_norag):
        raise ValueError(f"ckpt_paths ({len(ckpt_paths)}) != per_norag ({len(per_norag)})")
    pm: dict[str, dict[str, np.ndarray]] = {}
    for p, arr in zip(ckpt_paths, per_norag, strict=True):
        tag = _canonical_specuni_basin_tag(str(p))
        pm[tag] = {"norag": np.asarray(arr, dtype=np.float64)}
    return compute_specuni_basin_std(pm, group_ids, field="norag")


def compute_specuni_basin_std(
    per_model: dict[str, dict[str, np.ndarray]],
    group_ids: np.ndarray,
    *,
    basin_groups: Sequence[Sequence[str]] = (
        ("v26_physics_sev2_pf3", "data10x_v1_sev2_pf3"),
        ("v28_scratch_v26_sev2_pf3",),
        ("v29_clean_scratch_sev2_pf3", "v29_clean_v26_sev2_pf3"),
    ),
    field: str = "norag",
) -> np.ndarray:
    """Per-candidate std across independent Head-1 SpecUni basins (within-query z-scored).

    Strictly candidate-permutation invariant; returns zeros when fewer than 2 basins are available.
    """
    n = len(group_ids)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    basin_zs: list[np.ndarray] = []
    for grp in basin_groups:
        arrs = [
            np.asarray(per_model[nm][field], dtype=np.float64)
            for nm in grp
            if nm in per_model and field in per_model[nm]
        ]
        if not arrs:
            continue
        stacked = np.stack(arrs, axis=0)
        with np.errstate(all="ignore"):
            raw = np.nanmean(stacked, axis=0)
        tmp = pl.DataFrame({"qid": gids, "__v": raw})
        z = z_within_group(tmp, "__v", group=("qid",), clip_val=4.5)
        basin_zs.append(np.where(np.isfinite(raw), z, np.nan))
    if len(basin_zs) < 2:
        return np.full(n, np.nan, dtype=np.float64)
    mat = np.stack(basin_zs, axis=0)
    with np.errstate(all="ignore"):
        cnt = np.isfinite(mat).sum(axis=0)
        sd = np.nanstd(mat, axis=0)
    return np.where((cnt >= 2) & np.isfinite(sd), sd, np.nan)


def extract_regime_features(
    work: pl.DataFrame,
    feature_names: Sequence[str],
) -> np.ndarray:
    """Compute strictly candidate-permutation-invariant query-level regime features ``(N, D)``.

    Every feature is aggregated symmetrically over ``qid`` (never over candidate order or formula
    subset) and defaults cleanly to ``0.0`` when its underlying column is absent (ensuring
    zero-shift SwapGuard and partial-column fallback).
    """
    n = work.height
    d = len(feature_names)
    if d == 0 or n == 0:
        return np.zeros((n, d), dtype=np.float64)
    unknown = [f for f in feature_names if f not in SUPPORTED_REGIME_FEATURES]
    if unknown:
        raise ValueError(f"Unknown regime feature(s): {unknown}. Supported: {sorted(SUPPORTED_REGIME_FEATURES)}")

    q_ids = work.select(pl.col("qid").cast(pl.Int64))
    need = set(feature_names)
    q_cols: dict[str, pl.DataFrame] = {}

    # 1. Acquisition / ion-chemistry features (query-only, NaN-safe finite masking)
    for fname, col in (
        ("has_na", "q_has_na"),
        ("has_neg", "q_has_neg"),
        ("is_dual_pol", "q_is_dual_pol"),
        ("ce_absent", "q_ce_absent"),
        ("is_stepped_ce", "q_is_stepped_ce"),
    ):
        if fname in need and col in work.columns:
            fin_q = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
            q_cols[fname] = work.group_by(pl.col("qid").cast(pl.Int64)).agg(
                fin_q.mean().clip(0.0, 1.0).fill_null(0.0).fill_nan(0.0).alias(fname)
            )

    if ("log_pmz" in need or "heavy_pmz" in need) and "q_pmz" in work.columns:
        fin_pmz = pl.when(pl.col("q_pmz").is_finite() & (pl.col("q_pmz").cast(pl.Float64) > 0.0)).then(
            pl.col("q_pmz").cast(pl.Float64)
        ).otherwise(None)
        pmz_q = work.group_by(pl.col("qid").cast(pl.Int64)).agg(fin_pmz.mean().alias("__pmz"))
        if "log_pmz" in need:
            q_cols["log_pmz"] = pmz_q.select(
                "qid",
                pl.when(pl.col("__pmz").is_finite() & (pl.col("__pmz") > 0.0))
                .then(((pl.col("__pmz").clip(50.0, 5000.0).log() - float(np.log(350.0))) / 0.45).clip(-2.5, 2.5))
                .otherwise(0.0)
                .alias("log_pmz"),
            )
        if "heavy_pmz" in need:
            q_cols["heavy_pmz"] = pmz_q.select(
                "qid",
                pl.when(pl.col("__pmz").is_finite() & (pl.col("__pmz") > 0.0))
                .then(((pl.col("__pmz") - 450.0) / 150.0).clip(0.0, 2.5))
                .otherwise(0.0)
                .alias("heavy_pmz"),
            )

    if "log_n_scans" in need and "q_n_scans" in work.columns:
        fin_sc = pl.when(pl.col("q_n_scans").is_finite()).then(pl.col("q_n_scans").cast(pl.Float64)).otherwise(None)
        q_cols["log_n_scans"] = work.group_by(pl.col("qid").cast(pl.Int64)).agg(
            pl.when(fin_sc.mean().is_finite())
            .then(((fin_sc.mean().clip(0.0, 1000.0).log1p() - float(np.log1p(2.0))) / 0.8).clip(-1.5, 1.5))
            .otherwise(0.0)
            .alias("log_n_scans")
        )

    if "log_n_peaks" in need and "q_n_peaks" in work.columns:
        fin_pk = pl.when(pl.col("q_n_peaks").is_finite()).then(pl.col("q_n_peaks").cast(pl.Float64)).otherwise(None)
        q_cols["log_n_peaks"] = work.group_by(pl.col("qid").cast(pl.Int64)).agg(
            pl.when(fin_pk.mean().is_finite())
            .then(((fin_pk.mean().clip(0.0, 10000.0).log1p() - float(np.log1p(80.0))) / 1.0).clip(-2.5, 2.5))
            .otherwise(0.0)
            .alias("log_n_peaks")
        )

    # 2. C1 exact-match reliability
    if ("max_c1_prob" in need or "c1_strong" in need) and "c1_prob" in work.columns:
        c1_q = work.group_by(pl.col("qid").cast(pl.Int64)).agg(
            pl.when(pl.col("c1_prob").is_finite())
            .then(pl.col("c1_prob").cast(pl.Float64))
            .otherwise(None)
            .max()
            .fill_null(0.0)
            .clip(0.0, 1.0)
            .alias("__c1m")
        )
        if "max_c1_prob" in need:
            q_cols["max_c1_prob"] = c1_q.select("qid", pl.col("__c1m").alias("max_c1_prob"))
        if "c1_strong" in need:
            q_cols["c1_strong"] = c1_q.select(
                "qid", ((pl.col("__c1m") - 0.65) / 0.25).clip(0.0, 1.0).alias("c1_strong")
            )

    # 3. RAG analog-donor activity (shift-invariant max - median)
    need_su_rag = ("su_rag_span" in need) or ("rag_activity" in need)
    need_tc_rag = ("tc_rag_span" in need) or ("rag_activity" in need)
    su_span_df: pl.DataFrame | None = None
    tc_span_df: pl.DataFrame | None = None
    if need_su_rag and "specuni_rag" in work.columns and "specuni_norag" in work.columns:
        d_su = (
            pl.when(pl.col("specuni_rag").is_finite() & pl.col("specuni_norag").is_finite())
            .then(pl.col("specuni_rag").cast(pl.Float64) - pl.col("specuni_norag").cast(pl.Float64))
            .otherwise(None)
        )
        su_span_df = work.select(pl.col("qid").cast(pl.Int64), d_su.alias("__d")).group_by("qid").agg(
            (pl.col("__d").max() - pl.col("__d").median())
            .fill_null(0.0)
            .fill_nan(0.0)
            .clip(0.0, 50.0)
            .log1p()
            .clip(0.0, 2.5)
            .alias("su_rag_span")
        )
        if "su_rag_span" in need:
            q_cols["su_rag_span"] = su_span_df
    if need_tc_rag and "tc_v3_rag" in work.columns and "tc_v3_norag" in work.columns:
        d_tc = (
            pl.when(pl.col("tc_v3_rag").is_finite() & pl.col("tc_v3_norag").is_finite())
            .then(pl.col("tc_v3_rag").cast(pl.Float64) - pl.col("tc_v3_norag").cast(pl.Float64))
            .otherwise(None)
        )
        tc_span_df = work.select(pl.col("qid").cast(pl.Int64), d_tc.alias("__d")).group_by("qid").agg(
            ((pl.col("__d").max() - pl.col("__d").median()).fill_null(0.0).fill_nan(0.0).clip(0.0, 50.0).log1p() / 1.5)
            .clip(0.0, 2.5)
            .alias("tc_rag_span")
        )
        if "tc_rag_span" in need:
            q_cols["tc_rag_span"] = tc_span_df
    if "rag_activity" in need and (su_span_df is not None or tc_span_df is not None):
        base_q = q_ids.unique()
        if su_span_df is not None:
            base_q = base_q.join(su_span_df, on="qid", how="left")
        else:
            base_q = base_q.with_columns(pl.lit(0.0).alias("su_rag_span"))
        if tc_span_df is not None:
            base_q = base_q.join(tc_span_df, on="qid", how="left")
        else:
            base_q = base_q.with_columns(pl.lit(0.0).alias("tc_rag_span"))
        q_cols["rag_activity"] = base_q.select(
            "qid",
            (0.5 * (pl.col("su_rag_span").fill_null(0.0) + pl.col("tc_rag_span").fill_null(0.0))).alias("rag_activity"),
        )

    # 4. Forward-v5 explained fragmentation mass (inside vs outside 2-cut grammar)
    if "fwd5_expl_mean" in need or "fwd5_expl_top10" in need:
        expl_expr: pl.Expr | None = None
        if "fwd5_explained" in work.columns:
            expl_expr = (
                pl.when(pl.col("fwd5_explained").is_finite())
                .then(pl.col("fwd5_explained").cast(pl.Float64).clip(0.0, 1.0))
                .otherwise(None)
            )
        elif "fwd5_unmatched" in work.columns:
            expl_expr = (
                pl.when(pl.col("fwd5_unmatched").is_finite())
                .then((1.0 - pl.col("fwd5_unmatched").cast(pl.Float64)).clip(0.0, 1.0))
                .otherwise(None)
            )
        if expl_expr is not None:
            expl_df = work.select(pl.col("qid").cast(pl.Int64), expl_expr.alias("__ex"))
            if "fwd5_expl_mean" in need:
                q_cols["fwd5_expl_mean"] = expl_df.group_by("qid").agg(
                    ((pl.col("__ex").mean() - 0.50) / 0.20)
                    .clip(-2.5, 2.5)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                    .alias("fwd5_expl_mean")
                )
            if "fwd5_expl_top10" in need:
                q_cols["fwd5_expl_top10"] = (
                    expl_df.filter(pl.col("__ex").is_not_null())
                    .group_by("qid")
                    .agg(
                        ((pl.col("__ex").top_k(10).mean() - 0.65) / 0.20)
                        .clip(-2.5, 2.5)
                        .fill_null(0.0)
                        .fill_nan(0.0)
                        .alias("fwd5_expl_top10")
                    )
                )

    # 5. Forward-v5 Anchored Latent-CE rank shift activity
    if "fwd5_lce_shift" in need and "fwd5_lce_bilat" in work.columns and "fwd5_stock_bilat" in work.columns:
        z_lce = z_within_group(work, "fwd5_lce_bilat", group=("qid",), clip_val=4.5)
        z_st = z_within_group(work, "fwd5_stock_bilat", group=("qid",), clip_val=4.5)
        both_f5 = (
            work.select(pl.col("fwd5_lce_bilat").is_finite() & pl.col("fwd5_stock_bilat").is_finite())
            .to_series()
            .to_numpy()
        )
        diff_f5 = np.where(both_f5, z_lce - z_st, np.nan)
        q_cols["fwd5_lce_shift"] = (
            pl.DataFrame({"qid": work["qid"].cast(pl.Int64), "__df5": diff_f5})
            .with_columns(pl.col("__df5").fill_nan(None))
            .group_by("qid")
            .agg((pl.col("__df5").std() / 0.30).clip(0.0, 2.5).fill_null(0.0).fill_nan(0.0).alias("fwd5_lce_shift"))
        )

    # 6. SpecUni 3-basin epistemic disagreement (median ~0.15 across W1/H1/NP500, zero domain shift)
    if "su_basin_std" in need and "su_basin_std" in work.columns:
        q_cols["su_basin_std"] = work.group_by(pl.col("qid").cast(pl.Int64)).agg(
            (
                (
                    pl.when(pl.col("su_basin_std").is_finite())
                    .then(pl.col("su_basin_std").cast(pl.Float64))
                    .otherwise(None)
                    .mean()
                    - 0.15
                )
                / 0.10
            )
            .clip(-2.0, 3.0)
            .fill_null(0.0)
            .fill_nan(0.0)
            .alias("su_basin_std")
        )

    # 7. Unsupervised cross-family agreement & per-family peakedness (strictly candidate-symmetric)
    fam_map = {
        "su": "specuni_eff" if "specuni_eff" in work.columns else ("specuni_norag" if "specuni_norag" in work.columns else None),
        "e2e": "e2e_score" if "e2e_score" in work.columns else None,
        "tc": "tc_v3_rag_eff" if "tc_v3_rag_eff" in work.columns else ("tc_v3_norag" if "tc_v3_norag" in work.columns else None),
        "fwd": "fwd_v11_family" if "fwd_v11_family" in work.columns else ("fwd5_eff" if "fwd5_eff" in work.columns else None),
    }
    need_agree = [k for k in ("su", "e2e", "tc", "fwd") if f"agree_{k}" in need]
    need_peak = [k for k in ("su", "e2e", "tc", "fwd") if f"peak_{k}" in need]
    if need_agree or need_peak:
        avail_fams = {k: c for k, c in fam_map.items() if c is not None}
        z_fams: dict[str, pl.Series] = {}
        for k, col in avail_fams.items():
            fin = work.select(pl.col(col).is_finite().fill_null(False)).to_series().to_numpy()
            zv = z_within_group(work, col, group=("qid",), clip_val=4.5)
            z_fams[k] = pl.Series(f"__zf_{k}", np.where(fin, zv, np.nan), dtype=pl.Float64).fill_nan(None)
        zf_df = pl.DataFrame({"qid": work["qid"].cast(pl.Int64), **{f"__zf_{k}": s for k, s in z_fams.items()}})
        for k in need_peak:
            if k in avail_fams:
                q_cols[f"peak_{k}"] = zf_df.group_by("qid").agg(
                    ((pl.col(f"__zf_{k}").max() - 2.2) / 1.0)
                    .clip(-2.0, 2.5)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                    .alias(f"peak_{k}")
                )
        if need_agree and len(avail_fams) >= 2:
            pair_exprs: list[pl.Expr] = []
            keys_f = sorted(avail_fams.keys())
            for i_k, ka in enumerate(keys_f):
                for kb in keys_f[i_k + 1 :]:
                    pair_exprs.append(
                        pl.corr(f"__zf_{ka}", f"__zf_{kb}", method="pearson")
                        .fill_nan(None)
                        .alias(f"__r_{ka}_{kb}")
                    )
            corr_q = zf_df.group_by("qid").agg(pair_exprs)
            for k in need_agree:
                if k not in avail_fams:
                    continue
                rel_cols = [
                    f"__r_{min(k, o)}_{max(k, o)}" for o in keys_f if o != k
                ]
                num_e = sum(pl.col(c).fill_null(0.0) for c in rel_cols)
                den_e = sum(pl.col(c).is_not_null().cast(pl.Float64) for c in rel_cols)
                q_cols[f"agree_{k}"] = corr_q.select(
                    "qid",
                    pl.when(den_e > 0.0)
                    .then(((num_e / den_e - 0.40) / 0.25).clip(-2.5, 2.5))
                    .otherwise(0.0)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                    .alias(f"agree_{k}"),
                )

    out = np.zeros((n, d), dtype=np.float64)
    for j, fname in enumerate(feature_names):
        if fname in q_cols:
            joined = q_ids.join(q_cols[fname], on="qid", how="left", maintain_order="left")
            out[:, j] = joined[fname].fill_null(0.0).fill_nan(0.0).to_numpy()
    return out


def _simplex_regime_weights(
    bias: np.ndarray,
    B: np.ndarray,
    F: np.ndarray,
    *,
    min_share: float = 0.04,
    delta_clip: float = 1.5,
) -> np.ndarray:
    """Compute bounded, strictly positive query-level engine trust weights ``W (N, M)`` on simplex."""
    m = len(bias)
    min_s = min(float(min_share), 0.85 / max(1, m))
    free_m = 1.0 - m * min_s
    raw = F @ B.T if B.size else np.zeros((F.shape[0], m), dtype=np.float64)
    delta = float(delta_clip) * np.tanh(raw / float(delta_clip)) if delta_clip > 0.0 else raw
    u = bias[None, :] + delta
    u = u - u.max(axis=1, keepdims=True)
    ex = np.exp(u)
    sm = ex / ex.sum(axis=1, keepdims=True)
    return min_s + free_m * sm


@dataclass(frozen=True)
class PurePhysicsModel:
    """Strictly monotone consensus over spectrum-only physics engines (E2E, TreeCross, Forward+bilat).

    Combines standardized z-scores with bounded rank percentiles (``pct_mix``) and explicit
    absent-predicted-peak disproof (``-fwd40_unm_sum``) when available, returning NaN on rows
    where none of the physics engines are finite.

    Optional strictly candidate-symmetric query-level regime gating:
        ``u_m(q) = regime_bias[m] + delta_clip * tanh((B[m] @ z_regime(q)) / delta_clip)``
        ``w_m(q) = min_share + (1 - M * min_share) * softmax_m(u(q))``
    When ``regime_feature_names`` is empty, reduces bit-identically (0.0 ULP) to static ``weights``.
    """

    engine_cols: tuple[str, ...]
    weights: tuple[float, ...]
    alpha_bilat: float = 1.0
    w_neg_unm: float = 0.0
    pct_mix: float = 0.0
    include_fwd5_in_family: bool = False
    tc_v8_phys_weight: float = 0.0
    e2e_v11_weight: float = 0.0
    w_specduel_resid: float = 0.0
    specuni_blend_weight: float = 0.0
    w_su_inv_ortho: float = 0.0
    formula_local_cols: tuple[str, ...] = ()
    align_partial_coverage: bool = False
    regime_feature_names: tuple[str, ...] = ()
    regime_bias: tuple[float, ...] = ()
    regime_weights: tuple[tuple[float, ...], ...] = ()
    regime_min_share: float = 0.04
    regime_delta_clip: float = 1.5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PurePhysicsModel:
        out: dict = {}
        for k, v in d.items():
            if k == "regime_weights" and isinstance(v, (list, tuple)):
                out[k] = tuple(tuple(float(x) for x in row) for row in v)
            elif isinstance(v, list):
                out[k] = tuple(v)
            else:
                out[k] = v
        return cls(**out)

    def has_regime_gating(self) -> bool:
        return bool(self.regime_feature_names) and bool(self.regime_weights)

    def compute_regime_weights(self, df: pl.DataFrame, *, group: Sequence[str] = ("qid",)) -> np.ndarray:
        """Return per-row strictly positive engine weights ``W (N, M)`` (rows sum to 1)."""
        m = len(self.engine_cols)
        n = df.height
        if n == 0:
            return np.zeros((0, m), dtype=np.float64)
        if not self.has_regime_gating():
            w = np.asarray(self.weights, dtype=np.float64)
            w_s = w / max(float(w.sum()), 1e-12)
            return np.broadcast_to(w_s[None, :], (n, m)).copy()
        work_q = add_bilat_forward_column(
            df,
            group=("qid",),
            alpha_bilat=self.alpha_bilat,
            include_fwd5_in_family=self.include_fwd5_in_family,
            tc_v8_phys_weight=self.tc_v8_phys_weight,
            e2e_v11_weight=self.e2e_v11_weight,
        )
        F = extract_regime_features(work_q, self.regime_feature_names)
        bias = (
            np.asarray(self.regime_bias, dtype=np.float64)
            if len(self.regime_bias) == m
            else np.log(np.clip(np.asarray(self.weights, dtype=np.float64), 1e-4, 1.0))
        )
        B = np.asarray(self.regime_weights, dtype=np.float64)
        if B.shape != (m, len(self.regime_feature_names)):
            raise ValueError(
                f"regime_weights shape {B.shape} != expected {(m, len(self.regime_feature_names))}"
            )
        return _simplex_regime_weights(
            bias, B, F, min_share=self.regime_min_share, delta_clip=self.regime_delta_clip
        )

    def score(self, df: pl.DataFrame, *, group: Sequence[str] = ("qid",)) -> np.ndarray:
        assert_no_forbidden_features(df.columns, context="pure-physics-score")
        work = add_bilat_forward_column(
            df,
            group=group,
            alpha_bilat=self.alpha_bilat,
            include_fwd5_in_family=self.include_fwd5_in_family,
            tc_v8_phys_weight=self.tc_v8_phys_weight,
            e2e_v11_weight=self.e2e_v11_weight,
        )
        use_regime = self.has_regime_gating()
        W_reg: np.ndarray | None = None
        if use_regime:
            # Always extract query-level regime features under group=("qid",) so agree_*/peak_fwd
            # match fit_regime identically even when score() is called with group=("qid", "formula").
            work_q = (
                work
                if tuple(group) == ("qid",)
                else add_bilat_forward_column(
                    df,
                    group=("qid",),
                    alpha_bilat=self.alpha_bilat,
                    include_fwd5_in_family=self.include_fwd5_in_family,
                    tc_v8_phys_weight=self.tc_v8_phys_weight,
                    e2e_v11_weight=self.e2e_v11_weight,
                )
            )
            F = extract_regime_features(work_q, self.regime_feature_names)
            m_all = len(self.engine_cols)
            bias = (
                np.asarray(self.regime_bias, dtype=np.float64)
                if len(self.regime_bias) == m_all
                else np.log(np.clip(np.asarray(self.weights, dtype=np.float64), 1e-4, 1.0))
            )
            B = np.asarray(self.regime_weights, dtype=np.float64)
            if B.shape != (m_all, len(self.regime_feature_names)):
                raise ValueError(
                    f"regime_weights shape {B.shape} != expected {(m_all, len(self.regime_feature_names))}"
                )
            W_reg = _simplex_regime_weights(
                bias, B, F, min_share=self.regime_min_share, delta_clip=self.regime_delta_clip
            )

        fl_set = set(self.formula_local_cols)
        has_formula = "formula" in work.columns
        fl_group = tuple(dict.fromkeys([*group, "formula"])) if has_formula else tuple(group)
        active_engines: list[tuple[str, float | np.ndarray, Sequence[str], np.ndarray, np.ndarray]] = []
        for eng_i, (col, w) in enumerate(zip(self.engine_cols, self.weights, strict=True)):
            if col not in work.columns:
                continue
            if not use_regime and w <= 0.0:
                continue
            w_eff: float | np.ndarray = W_reg[:, eng_i] if W_reg is not None else float(w)
            col_grp = fl_group if col in fl_set else group
            fin = work.select(pl.col(col).is_finite().fill_null(False)).to_series().to_numpy()
            z = z_within_group(work, col, group=col_grp, clip_val=4.5)
            if self.pct_mix > 0.0:
                p = 1.73205 * pct_within_group(work, col, group=col_grp)
                val = (1.0 - self.pct_mix) * z + self.pct_mix * p
            else:
                val = z
            active_engines.append((col, w_eff, col_grp, fin, val))

        if self.align_partial_coverage and len(active_engines) >= 2:
            # Find highest-coverage reference engine; align partial-coverage engines' (mean, std)
            # on their finite subset to the reference engine so uncovered rows have 0.000-sigma
            # boundary shift. Identical to raw weighted average when all engines share coverage!
            counts = [int(e[3].sum()) for e in active_engines]
            max_cnt = max(counts)
            ref_idx = counts.index(max_cnt)
            _, _, _, ref_fin, ref_val = active_engines[ref_idx]
            grp_list = list(group)
            for idx, (col, w, col_grp, fin, val) in enumerate(active_engines):
                if idx == ref_idx or int(fin.sum()) == max_cnt:
                    continue
                both = fin & ref_fin
                if not both.any():
                    continue
                wk_al = work.select(*grp_list).with_columns(
                    pl.Series("__rv", np.where(both, ref_val, np.nan)).fill_nan(None),
                )
                stats = wk_al.select(
                    mu=pl.col("__rv").mean().over(*grp_list).fill_null(0.0).fill_nan(0.0),
                    sd=pl.col("__rv").std().over(*grp_list).fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0),
                )
                mu_r = stats["mu"].to_numpy()
                sd_r = stats["sd"].to_numpy()
                aligned_val = np.where(both, mu_r + sd_r * val, val)
                active_engines[idx] = (col, w, col_grp, fin, aligned_val)

        num = np.zeros(work.height, dtype=np.float64)
        den = np.zeros(work.height, dtype=np.float64)
        for _, w, _, fin, val in active_engines:
            num += np.where(fin, w * val, 0.0)
            den += np.where(fin, w, 0.0)
        if self.w_neg_unm > 0.0 and "fwd40_unm_sum" in work.columns:
            fin = work.select(pl.col("fwd40_unm_sum").is_finite().fill_null(False)).to_series().to_numpy()
            neg = work.with_columns((-pl.col("fwd40_unm_sum")).alias("__neg_unm"))
            z_u = z_within_group(neg, "__neg_unm", group=group, clip_val=4.5)
            num += np.where(fin, self.w_neg_unm * z_u, 0.0)
            den += np.where(fin, self.w_neg_unm, 0.0)
        base = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)
        if self.w_su_inv_ortho > 0.0 and "specuni_norag" in work.columns and "specuni_fwd" in work.columns:
            z_inv = compute_su_inv_ortho(work, group=group, clip_val=4.5)
            base = np.where(np.isfinite(base), base + self.w_su_inv_ortho * z_inv, base)
        if self.w_specduel_resid > 0.0 and "sd_phys_resid" in work.columns:
            # Native bag_spec_gate-gated comparative residual: center on finite rows (0-sigma partial-coverage bias)
            # without dividing by std so bag_spec_gate cleanly suppresses foreign/SwapGuard-perm spectra.
            grp = list(group)
            x = pl.when(pl.col("sd_phys_resid").is_finite()).then(pl.col("sd_phys_resid").cast(pl.Float64)).otherwise(None)
            sd_c = (x - x.mean().over(grp)).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0)
            sd_arr = work.select(sd_c).to_series().to_numpy()
            base = np.where(np.isfinite(base), base + self.w_specduel_resid * sd_arr, base)
        if self.specuni_blend_weight > 0.0 and "specuni_score" in work.columns:
            # Zero-bias centered z-blend of SpecUni with the PurePhysics consensus base:
            # exact (1 - w)*z(base) + w*z(specuni) at 100% overlap, 0.000-sigma bias on uncovered rows.
            w_tmp = work.with_columns(pl.Series("__pp_base", base, dtype=pl.Float64))
            expr_su = _centered_z_upgrade_expr(w_tmp, "__pp_base", "specuni_score", list(group), self.specuni_blend_weight)
            if expr_su is not None:
                base = w_tmp.select(expr_su).to_series().to_numpy()
        return base

    @classmethod
    def fit(
        cls,
        df: pl.DataFrame,
        is_true: np.ndarray,
        query_weights: dict[int, float] | None = None,
        *,
        engine_cols: Sequence[str] = CORE_PHYSICS_COLS,
        extra_plugin_cols: Sequence[str] = (),
        group: Sequence[str] = ("qid", "formula"),
        alpha_bilat: float = 1.0,
        w_neg_unm: float = 0.0,
        pct_mix: float = 0.0,
        l2: float = 0.35,
        min_weight_share: float = 0.15,
        include_fwd5_in_family: bool = False,
        tc_v8_phys_weight: float = 0.0,
        e2e_v11_weight: float = 0.0,
        w_specduel_resid: float = 0.0,
        specuni_blend_weight: float = 0.0,
        w_su_inv_ortho: float = 0.0,
        formula_local_cols: Sequence[str] = (),
    ) -> PurePhysicsModel:
        """Fit strictly positive, diversified physics consensus weights on W1 disjoint listed rows."""
        assert_no_forbidden_features(df.columns, context="pure-physics-fit")
        work = add_bilat_forward_column(
            df,
            group=group,
            alpha_bilat=alpha_bilat,
            include_fwd5_in_family=include_fwd5_in_family,
            tc_v8_phys_weight=tc_v8_phys_weight,
            e2e_v11_weight=e2e_v11_weight,
        )
        present = tuple(dict.fromkeys(c for c in (*engine_cols, *extra_plugin_cols) if c in work.columns))
        if not present:
            raise ValueError("no physics columns present to fit PurePhysicsModel")

        # Require finite values on core engines (not optional partial-coverage plugins) so partial plugins never drop rows
        core_req = [c for c in engine_cols if c in work.columns] or list(present)
        all_fin = np.ones(work.height, dtype=bool)
        for c in core_req:
            all_fin &= work.select(pl.col(c).is_finite().fill_null(False)).to_series().to_numpy()
        work_f = work.filter(pl.Series(all_fin))
        t_f = is_true[all_fin].astype(bool)

        fl_set = set(formula_local_cols)
        has_formula = "formula" in work_f.columns
        fl_group = tuple(dict.fromkeys([*group, "formula"])) if has_formula else tuple(group)
        Z = np.column_stack([
            (1.0 - pct_mix) * z_within_group(work_f, c, group=(fl_group if c in fl_set else group), clip_val=4.5)
            + pct_mix * 1.73205 * pct_within_group(work_f, c, group=(fl_group if c in fl_set else group))
            for c in present
        ])
        grp_cols = list(group)
        order = work_f.select(*grp_cols).with_row_index("__pos").sort(grp_cols)["__pos"].to_numpy()
        Z_ord = Z[order]
        t_ord = t_f[order]
        q_ord = work_f["qid"].to_numpy()[order]
        gkeys = work_f.select(grp_cols).to_numpy()[order]

        starts, ends, t_idx, g_w = [], [], [], []
        n = len(order)
        i = 0
        while i < n:
            j = i + 1
            while j < n and np.array_equal(gkeys[j], gkeys[i]):
                j += 1
            if j - i >= 2:
                hits = np.flatnonzero(t_ord[i:j])
                if len(hits) >= 1:
                    w_q = 1.0 if query_weights is None else float(query_weights.get(int(q_ord[i]), 0.0))
                    if w_q > 0.0:
                        starts.append(i)
                        ends.append(j)
                        t_idx.append(int(hits[0]))
                        g_w.append(w_q)
            i = j

        starts_a = np.asarray(starts, dtype=np.int64)
        ends_a = np.asarray(ends, dtype=np.int64)
        t_a = np.asarray(t_idx, dtype=np.int64)
        w_a = np.asarray(g_w, dtype=np.float64)

        # Principled family-balanced prior: Forward family carries strong share, alongside SpecUni / TreeCross / E2E.
        prior_map = {
            "e2e_score": 0.34,
            "tc_rag": 0.16,
            "fwd_family": 0.50,
            "specuni_score": 0.40,
            "specuni_eff": 0.45,
            "specuni_norag": 0.45,
            "tc_v3_rag_eff": 0.22,
            "tc_v3_norag": 0.14,
            "fwd_v11_family": 0.25,
            "fwd5_eff": 0.18,
            "fwd45_eff": 0.12,
            "s1u_v5": 0.25,
        }
        prior_w = np.array([prior_map.get(c, 0.20) for c in present], dtype=np.float64)
        prior_w = prior_w / prior_w.sum()

        # Single-engine shortcut (e.g., standalone SpecUni replacing the legacy multi-engine stack)
        if len(present) == 1:
            return cls(
                engine_cols=present,
                weights=(1.0,),
                alpha_bilat=alpha_bilat,
                w_neg_unm=w_neg_unm,
                pct_mix=pct_mix,
                include_fwd5_in_family=include_fwd5_in_family,
                tc_v8_phys_weight=tc_v8_phys_weight,
                e2e_v11_weight=e2e_v11_weight,
                w_specduel_resid=w_specduel_resid,
                specuni_blend_weight=specuni_blend_weight,
                w_su_inv_ortho=w_su_inv_ortho,
                formula_local_cols=tuple(formula_local_cols),
            )

        # Optimize on the exact simplex around the family-balanced prior with explicit bounds per engine
        # so W1's missing bilat_log never collapses the Forward family's share.
        k_eng = len(present)
        min_share = min(min_weight_share, 0.85 / k_eng)
        free_mass = 1.0 - k_eng * min_share
        # Prior logits matching prior_w under min_share + free_mass * softmax(u_prior)
        p_excess = np.clip((prior_w - min_share) / max(free_mass, 1e-6), 1e-3, 1.0)
        u_prior = np.log(p_excess)
        u_prior = u_prior - u_prior.mean()

        def _simplex(u: np.ndarray) -> np.ndarray:
            ex = np.exp(u - u.max())
            return min_share + free_mass * (ex / ex.sum())

        def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            temp = params[0]
            u = params[1:]
            ex = np.exp(u - u.max())
            sm = ex / ex.sum()
            w = min_share + free_mass * sm
            logits = temp * (Z_ord @ w)
            nll, g_log = _group_softmax_nll_and_grad(logits, starts_a, ends_a, t_a, w_a)
            g_w = temp * (Z_ord.T @ g_log)
            g_temp = float(np.dot(g_log, Z_ord @ w))
            g_u = free_mass * sm * (g_w - float(np.dot(sm, g_w)))
            du = u - u_prior
            loss = nll + 0.5 * l2 * float(np.dot(du, du)) + 0.5 * 0.05 * float((temp - 1.5) ** 2)
            grad = np.concatenate([[g_temp + 0.05 * (temp - 1.5)], g_u + l2 * du])
            return loss, grad

        x0 = np.concatenate([[1.5], u_prior])
        # Keep each engine within +/-0.6 log-odds of its family-balanced prior
        bounds = [(0.2, 5.0)] + [(float(up - 0.6), float(up + 0.6)) for up in u_prior]
        res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
        w_fit = _simplex(res.x[1:])
        return cls(
            engine_cols=present,
            weights=tuple(float(v) for v in w_fit),
            alpha_bilat=alpha_bilat,
            w_neg_unm=w_neg_unm,
            pct_mix=pct_mix,
            include_fwd5_in_family=include_fwd5_in_family,
            tc_v8_phys_weight=tc_v8_phys_weight,
            e2e_v11_weight=e2e_v11_weight,
            w_specduel_resid=w_specduel_resid,
            specuni_blend_weight=specuni_blend_weight,
            w_su_inv_ortho=w_su_inv_ortho,
            formula_local_cols=tuple(formula_local_cols),
        )

    @classmethod
    def fit_regime(
        cls,
        df: pl.DataFrame,
        is_true: np.ndarray,
        regime_feature_names: Sequence[str],
        *,
        engine_cols: Sequence[str] = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        prior_weights: Sequence[float] | None = None,
        query_weights: dict[int, float] | None = None,
        groups: Sequence[Sequence[str]] = (("qid",), ("qid", "formula")),
        group_loss_weights: Sequence[float] | None = None,
        alpha_bilat: float = 1.0,
        w_su_inv_ortho: float = 0.05,
        align_partial_coverage: bool = True,
        l2_bias: float = 0.25,
        l2_regime: float = 0.50,
        regime_min_share: float = 0.04,
        regime_delta_clip: float = 1.5,
        fix_bias: bool = False,
        bias_bound: float = 0.85,
        regime_bound: float = 1.5,
    ) -> PurePhysicsModel:
        """Fit strictly candidate-symmetric query-level regime engine trust ``w_m(q)`` via L-BFGS-B.

        Parameterizes strictly positive, bounded simplex weights:
            ``u_m(q) = a_m + delta_clip * tanh((B_m @ z_regime(q)) / delta_clip)``
            ``w_m(q) = min_share + (1 - M * min_share) * softmax_m(u(q))``
        with exact analytic gradients over one or more ranking groupings (e.g. joint full-query
        ``("qid",)`` and within-formula ``("qid", "formula")``).
        """
        assert_no_forbidden_features(df.columns, context="pure-physics-fit-regime")
        work_base = add_bilat_forward_column(
            df,
            group=("qid",),
            alpha_bilat=alpha_bilat,
        )
        present = tuple(dict.fromkeys(c for c in engine_cols if c in work_base.columns))
        if len(present) < 2:
            raise ValueError(f"fit_regime requires >= 2 present engines, got {present}")
        r_names = tuple(regime_feature_names)
        m_eng = len(present)
        d_reg = len(r_names)
        min_s = min(float(regime_min_share), 0.85 / m_eng)
        free_m = 1.0 - m_eng * min_s

        if prior_weights is not None and len(prior_weights) == m_eng:
            pw = np.asarray(prior_weights, dtype=np.float64)
            pw = pw / max(float(pw.sum()), 1e-12)
        else:
            pmap = {
                "specuni_eff": 0.25,
                "e2e_score": 0.25,
                "tc_v3_rag_eff": 0.10,
                "fwd_v11_family": 0.40,
                "fwd5_eff": 0.26,
                "fwd45_eff": 0.14,
            }
            pw = np.array([pmap.get(c, 1.0 / m_eng) for c in present], dtype=np.float64)
            pw = pw / pw.sum()

        p_ex = np.clip((pw - min_s) / max(free_m, 1e-6), 1e-3, 1.0)
        a_prior = np.log(p_ex)
        a_prior = a_prior - float(a_prior.mean())

        # Extract query-level regime features ONCE (strictly over qid)
        F_full = extract_regime_features(work_base, r_names)

        # Build ranking tasks for each requested grouping
        if group_loss_weights is None:
            glw = [1.0 / len(groups)] * len(groups)
        else:
            s_glw = sum(float(x) for x in group_loss_weights)
            glw = [float(x) / max(s_glw, 1e-12) for x in group_loss_weights]

        tasks: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for g_cols_raw, task_w in zip(groups, glw, strict=True):
            g_cols = [c for c in g_cols_raw if c in df.columns]
            if not g_cols or task_w <= 0.0:
                continue
            wk = add_bilat_forward_column(df, group=g_cols, alpha_bilat=alpha_bilat)
            # Keep rows where at least 2 configured engines are finite (covers partial-coverage slates too)
            fin_mat = np.column_stack(
                [wk.select(pl.col(c).is_finite().fill_null(False)).to_series().to_numpy() for c in present]
            )
            row_ok = fin_mat.sum(axis=1) >= 2
            if not row_ok.any():
                continue
            wk_f = wk.filter(pl.Series(row_ok))
            t_f = is_true[row_ok].astype(bool)
            F_f = F_full[row_ok]
            fin_f = fin_mat[row_ok]

            # Build standardized engine matrix (with optional partial-coverage alignment to highest-cov ref)
            z_cols = [z_within_group(wk_f, c, group=g_cols, clip_val=4.5) for c in present]
            if align_partial_coverage:
                cnts = [int(fin_f[:, idx].sum()) for idx in range(m_eng)]
                max_c = max(cnts)
                ref_i = cnts.index(max_c)
                ref_fin = fin_f[:, ref_i]
                ref_val = z_cols[ref_i]
                for idx in range(m_eng):
                    if idx == ref_i or cnts[idx] == max_c:
                        continue
                    both = fin_f[:, idx] & ref_fin
                    if not both.any():
                        continue
                    wk_al = wk_f.select(*g_cols).with_columns(
                        pl.Series("__rv", np.where(both, ref_val, np.nan)).fill_nan(None)
                    )
                    st_al = wk_al.select(
                        mu=pl.col("__rv").mean().over(*g_cols).fill_null(0.0).fill_nan(0.0),
                        sd=pl.col("__rv").std().over(*g_cols).fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0),
                    )
                    z_cols[idx] = np.where(
                        both, st_al["mu"].to_numpy() + st_al["sd"].to_numpy() * z_cols[idx], z_cols[idx]
                    )
            Z_f = np.column_stack([np.where(fin_f[:, idx], z_cols[idx], 0.0) for idx in range(m_eng)])

            order = wk_f.select(*g_cols).with_row_index("__pos").sort(g_cols)["__pos"].to_numpy()
            Z_ord = Z_f[order]
            fin_ord = fin_f[order]
            t_ord = t_f[order]
            q_ord = wk_f["qid"].to_numpy()[order]
            F_ord = F_f[order]
            gkeys = wk_f.select(g_cols).to_numpy()[order]

            starts, ends, t_idx, g_w, f_grp = [], [], [], [], []
            n_o = len(order)
            i = 0
            while i < n_o:
                j = i + 1
                while j < n_o and np.array_equal(gkeys[j], gkeys[i]):
                    j += 1
                if j - i >= 2:
                    hits = np.flatnonzero(t_ord[i:j])
                    if len(hits) >= 1:
                        w_q = 1.0 if query_weights is None else float(query_weights.get(int(q_ord[i]), 0.0))
                        if w_q > 0.0:
                            starts.append(i)
                            ends.append(j)
                            t_idx.append(int(hits[0]))
                            g_w.append(w_q)
                            f_grp.append(F_ord[i])
                i = j
            if starts:
                tasks.append((
                    task_w,
                    Z_ord,
                    fin_ord.astype(np.float64),
                    np.asarray(starts, dtype=np.int64),
                    np.asarray(ends, dtype=np.int64),
                    np.asarray(t_idx, dtype=np.int64),
                    np.asarray(g_w, dtype=np.float64),
                    np.asarray(f_grp, dtype=np.float64),
                ))

        if not tasks:
            raise ValueError("fit_regime found zero valid training groups")

        d_clip = float(regime_delta_clip)

        def _unpack(params: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            temp = float(params[0])
            if fix_bias:
                a = a_prior.copy()
                B = params[1:].reshape(m_eng, d_reg) if d_reg > 0 else np.zeros((m_eng, 0), dtype=np.float64)
            else:
                a = params[1 : 1 + m_eng]
                B = (
                    params[1 + m_eng :].reshape(m_eng, d_reg)
                    if d_reg > 0
                    else np.zeros((m_eng, 0), dtype=np.float64)
                )
            return temp, a, B

        def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            temp, a, B = _unpack(params)
            loss_tot = 0.0
            g_temp_tot = 0.0
            g_a_tot = np.zeros(m_eng, dtype=np.float64)
            g_B_tot = np.zeros((m_eng, d_reg), dtype=np.float64)

            for task_w, Z_ord, fin_ord, starts_a, ends_a, t_a, w_a, F_grp in tasks:
                n_g = len(starts_a)
                # Compute per-group weights W_grp (G, M)
                raw = F_grp @ B.T if d_reg > 0 else np.zeros((n_g, m_eng), dtype=np.float64)
                if d_clip > 0.0:
                    th = np.tanh(raw / d_clip)
                    delta = d_clip * th
                    d_delta_draw = 1.0 - th * th
                else:
                    delta = raw
                    d_delta_draw = np.ones_like(raw)
                u = a[None, :] + delta
                u = u - u.max(axis=1, keepdims=True)
                ex = np.exp(u)
                sm = ex / ex.sum(axis=1, keepdims=True)
                W_grp = min_s + free_m * sm  # (G, M)

                # Forward pass per group (handles partial finite masks cleanly)
                total_w = float(w_a.sum())
                g_u_grp = np.zeros((n_g, m_eng), dtype=np.float64)
                task_loss = 0.0
                for g in range(n_g):
                    s, e = int(starts_a[g]), int(ends_a[g])
                    t_i = int(t_a[g])
                    wq = float(w_a[g]) / total_w
                    wg = W_grp[g]  # (M,)
                    Zg = Z_ord[s:e]  # (K, M)
                    Fg = fin_ord[s:e]  # (K, M)
                    num_k = Zg @ wg  # (K,)
                    den_k = np.maximum(Fg @ wg, 1e-12)  # (K,)
                    sc_k = num_k / den_k  # (K,)
                    seg = temp * sc_k
                    mx = float(seg.max())
                    ex_k = np.exp(seg - mx)
                    z_k = float(ex_k.sum())
                    p_k = ex_k / z_k
                    task_loss -= wq * (seg[t_i] - mx - np.log(z_k))
                    p_k[t_i] -= 1.0
                    g_seg = wq * p_k  # (K,)
                    g_temp_tot += task_w * float(np.dot(g_seg, sc_k))
                    # d(sc_k)/d(wg) = (Zg - sc_k[:, None] * Fg) / den_k[:, None]
                    g_sc = (task_w * temp) * (g_seg / den_k)  # (K,)
                    g_wg = Zg.T @ g_sc - Fg.T @ (g_sc * sc_k)  # (M,)
                    sm_g = sm[g]
                    g_u_grp[g] = free_m * sm_g * (g_wg - float(np.dot(sm_g, g_wg)))

                loss_tot += task_w * task_loss
                g_a_tot += g_u_grp.sum(axis=0)
                if d_reg > 0:
                    g_raw = g_u_grp * d_delta_draw  # (G, M)
                    g_B_tot += g_raw.T @ F_grp  # (M, D)

            # L2 priors
            loss_tot += 0.5 * 0.05 * float((temp - 1.5) ** 2)
            g_temp_tot += 0.05 * (temp - 1.5)
            if not fix_bias:
                da = a - a_prior
                loss_tot += 0.5 * l2_bias * float(np.dot(da, da))
                g_a_tot += l2_bias * da
            if d_reg > 0:
                loss_tot += 0.5 * l2_regime * float(np.sum(B * B))
                g_B_tot += l2_regime * B

            if fix_bias:
                grad = np.concatenate([[g_temp_tot], g_B_tot.ravel()])
            else:
                grad = np.concatenate([[g_temp_tot], g_a_tot, g_B_tot.ravel()])
            return loss_tot, grad

        if fix_bias:
            x0 = np.concatenate([[1.5], np.zeros(m_eng * d_reg, dtype=np.float64)])
            bounds = [(0.2, 5.0)] + [(-float(regime_bound), float(regime_bound))] * (m_eng * d_reg)
        else:
            x0 = np.concatenate([[1.5], a_prior, np.zeros(m_eng * d_reg, dtype=np.float64)])
            bounds = (
                [(0.2, 5.0)]
                + [(float(ap - bias_bound), float(ap + bias_bound)) for ap in a_prior]
                + [(-float(regime_bound), float(regime_bound))] * (m_eng * d_reg)
            )

        res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
        _, a_fit, B_fit = _unpack(res.x)
        # Center a_fit (exact under softmax); preserve B_fit bit-exact because tanh is non-linear.
        a_fit = a_fit - float(a_fit.mean())
        ex_a = np.exp(a_fit - a_fit.max())
        w_base = min_s + free_m * (ex_a / ex_a.sum())
        return cls(
            engine_cols=present,
            weights=tuple(float(v) for v in w_base),
            alpha_bilat=alpha_bilat,
            w_su_inv_ortho=w_su_inv_ortho,
            align_partial_coverage=align_partial_coverage,
            regime_feature_names=r_names,
            regime_bias=tuple(float(v) for v in a_fit),
            regime_weights=tuple(tuple(float(x) for x in row) for row in B_fit),
            regime_min_share=min_s,
            regime_delta_clip=d_clip,
        )


# ==============================================================================
# Pillar 2: Arm 1 — Scale-Invariant, Reliability-Gated Within-Formula + Hypothesis Model
# ==============================================================================


@dataclass(frozen=True)
class Arm1WithinFormulaModel:
    """Factorized low-DOF within-formula final decision layer.

    Logit on listed rows inside ``(qid, formula)``:
        u(i) = z_s2(i)
             + w_s2_gap_z * s2_gap_z(i)
             + w_c2(query) * (alpha_q * z_q(i) + (1 - alpha_q) * z_pmi(i))
             + w_phys * resid_phys(i)
             + w_w5 * resid_w5(i)
             + sum_{plugin} w_p * resid_p(i)

    where:
      - ``w_c2(query) = w_c2_lo + (w_c2_hi - w_c2_lo) * sigmoid(gate_bias + gate_weights @ r_c2(query))``
        smoothly scales c2 weight in v7-fix units (where v7-fix uses constant 2.0 everywhere)
        from ``w_c2_lo`` on OOD spectra up to ``w_c2_hi`` on confident in-distribution spectra,
      - ``resid_phys(i) = clip(z(P_phys) - z_s2_on_P(i), -4, +4)`` injects the SwapGuard-clean
        Pure-Physics Consensus as ONE unified expert with zero tail inversion,
      - Arm 1a preserves member slots strictly (``member_only_within_formula=True``);
      - Arm 1b also applies mask-robust F0 + ``resid_phys`` upgrade on hypothesis slots.
    """

    w_s2_gap_z: float
    w_c2_lo: float
    w_c2_hi: float
    alpha_q: float
    gate_bias: float
    gate_weights: tuple[float, ...]
    w_phys: float
    w_w5: float
    extra_plugin_cols: tuple[str, ...]
    extra_plugin_weights: tuple[float, ...]
    physics_model: PurePhysicsModel
    hyp_f0_extra: float = 0.0
    hyp_f0_rank_extra: float = 0.0
    hyp_phys_weight: float = 0.0
    ionize_margin_gate: float = 0.0
    w_specuni: float = 0.0
    hyp_specuni_weight: float = 0.0
    specuni_anchor: bool = False
    base_anchor_col: str = "s2"
    cross_formula_member: bool = False
    w_phys_q: float = 0.0
    w_f0_m: float = 0.0
    w_fh_m: float = 0.0
    fh_null_gap: float = -4.0
    hyp_fh_weight: float = 0.0
    null_safe_f0: bool = False
    additive_phys: bool = False
    centered_hyp_phys: bool = False
    score_written_hyp_phys: bool = False
    use_r5_corr_pq_q: bool = False
    w_pq_ood: float = 0.0
    cf_v12_mode: bool = False
    w_s2_f: float = 0.0
    w_s_q: float = 0.0
    wf_anchor_model: dict | None = None
    cf_blend_base: float = 0.0
    cf_blend_ood: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Arm1WithinFormulaModel:
        d2 = dict(d)
        if isinstance(d2["physics_model"], dict):
            d2["physics_model"] = PurePhysicsModel.from_dict(d2["physics_model"])
        wf_anc = d2.get("wf_anchor_model")
        return cls(
            **{
                k: (wf_anc if k == "wf_anchor_model" else (tuple(v) if isinstance(v, list) else v))
                for k, v in d2.items()
            }
        )

    @staticmethod
    def _top25_neg_gap(
        work: pl.DataFrame,
        col: str,
        clip_lo: float = -8.0,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Top-25 query std-normalized non-positive gap (eliminates flat +6.0 head clipping).

        When `valid_mask` is provided, masked-out rows (e.g. rescued rows carrying synthetic `s`)
        are nulled BEFORE sorting and computing per-query `head(25).std()` so they cannot perturb
        real Stage-A candidates' normalization scale.
        """
        if work.is_empty() or col not in work.columns:
            return np.zeros(work.height, dtype=np.float64)
        v_raw = pl.col(col).cast(pl.Float64).fill_nan(None)
        if valid_mask is not None:
            mask_arr = np.asarray(valid_mask, dtype=bool)
            src = work.select("qid", v_raw.alias("__v_raw")).with_columns(
                pl.when(pl.Series("__valid", mask_arr))
                .then(pl.col("__v_raw"))
                .otherwise(None)
                .alias("__v")
            )
        else:
            src = work.select("qid", v_raw.alias("__v"))
        t25 = (
            src.select("qid", "__v")
            .sort(["qid", "__v"], descending=[False, True], nulls_last=True)
            .group_by("qid")
            .agg(
                __mx=pl.col("__v").first(),
                __sd=pl.col("__v").head(25).std().fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0),
            )
        )
        j = src.select("qid", "__v").join(t25, on="qid", how="left", maintain_order="left")
        return (
            ((j["__v"] - j["__mx"]) / j["__sd"])
            .clip(clip_lo, 0.0)
            .fill_null(clip_lo)
            .fill_nan(clip_lo)
            .to_numpy()
        )

    @staticmethod
    def _within_formula_neg_gap(work: pl.DataFrame, col: str, clip_lo: float = -6.0) -> np.ndarray:
        """Non-positive within-(qid, formula) gap (zero wrong-formula top-isomer inflation)."""
        if work.is_empty() or col not in work.columns:
            return np.zeros(work.height, dtype=np.float64)
        x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
        sd = x.std().over("qid", "formula").fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0)
        return (
            work.select(((x - x.max().over("qid", "formula")) / sd).clip(clip_lo, 0.0).fill_null(0.0).fill_nan(0.0))
            .to_series()
            .to_numpy()
        )

    def _design_listed(self, listed: pl.DataFrame) -> dict[str, np.ndarray]:
        p_phys = self.physics_model.score(listed, group=("qid", "formula"))
        need_pq = self.cross_formula_member or self.use_r5_corr_pq_q or (self.w_pq_ood != 0.0)
        p_phys_q = self.physics_model.score(listed, group=("qid",)) if need_pq else p_phys
        work = listed.with_columns(
            pl.Series("__p_phys", p_phys),
            pl.Series("__p_phys_q", p_phys_q),
        )
        base_col = self.base_anchor_col if (self.base_anchor_col in work.columns) else "s2"
        use_su_anchor = self.specuni_anchor and ("specuni_score" in work.columns)
        anchor_grp: tuple[str, ...] = ("qid",) if self.cross_formula_member else ("qid", "formula")
        use_cf12 = bool(self.cf_v12_mode and self.cross_formula_member and not use_su_anchor)
        if use_su_anchor:
            # Pure SpecUni anchor on scored rows with exact 0.000-sigma tail fallback to base_col
            expr_a = _centered_z_upgrade_expr(work, base_col, "specuni_score", list(anchor_grp), 1.0, clip_val=6.0)
            assert expr_a is not None
            z_s2 = work.select(expr_a.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()
            anchor_col = "specuni_score"
        elif use_cf12:
            z_s2 = self._top25_neg_gap(work, base_col, clip_lo=-8.0)
            anchor_col = base_col
        else:
            z_s2 = z_within_group(work, base_col, group=anchor_grp, clip_val=6.0)
            anchor_col = base_col
        # Top-1-only normalized margin: positive ONLY on the anchor leader of each group
        # (protects clear C1/easy-C2 heads WITHOUT double-counting z_s2 across the rest of the list!).
        s2_clean = (
            pl.when(pl.col(anchor_col).is_finite()).then(pl.col(anchor_col).cast(pl.Float64)).otherwise(None)
            if anchor_col in work.columns
            else pl.lit(None, dtype=pl.Float64)
        )
        if use_cf12:
            t25_sd = (
                work.select("qid", s2_clean.alias("__s2"))
                .sort(["qid", "__s2"], descending=[False, True], nulls_last=True)
                .group_by("qid")
                .agg(__sd=pl.col("__s2").head(25).std().fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0))
            )
            s2_sd = work.select("qid").join(t25_sd, on="qid", how="left", maintain_order="left")["__sd"].fill_null(1.0).to_numpy()
        else:
            s2_sd = (
                work.select(s2_clean.std().over(*anchor_grp).fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0))
                .to_series()
                .to_numpy()
            )
        ag_list = list(anchor_grp)
        top2 = (
            work.select(*ag_list, s2_clean.alias("s2"))
            .sort([*ag_list, "s2"], descending=[*([False] * len(ag_list)), True], nulls_last=True)
            .group_by(ag_list)
            .agg(
                __s2_first=pl.col("s2").first(),
                __s2_second=pl.col("s2").slice(1, 1).first(),
            )
        )
        t2 = work.select(*ag_list, s2_clean.alias("s2")).join(top2, on=ag_list, how="left", maintain_order="left")
        lead = (t2["s2"] - t2["__s2_second"]).clip(0.0, None).fill_null(0.0).fill_nan(0.0).to_numpy()
        is_first = (t2["s2"] >= t2["__s2_first"] - 1e-12).fill_null(False).to_numpy()
        s2_gap_z = np.where(is_first, np.clip(lead / np.maximum(s2_sd, 1e-6), 0.0, 4.0), 0.0)
        grp_margin = (t2["__s2_first"] - t2["__s2_second"]).clip(0.0, None).fill_null(0.0).fill_nan(0.0).to_numpy()
        s2_grp_margin_z = np.clip(grp_margin / np.maximum(s2_sd, 1e-6), 0.0, 4.0)
        # c2 (q, pmi) is strictly formula-conditioned, so ALWAYS standardize within ("qid", "formula")!
        s2_is_null = (
            (work[base_col].cast(pl.Float64).is_null() | work[base_col].cast(pl.Float64).is_nan()).to_numpy()
            if base_col in work.columns
            else np.ones(work.height, dtype=bool)
        )
        if use_cf12:
            # Neutralize z_s2 & s_q on live FormulaHead-rescued DB rows (s2 is NULL; all offline W1/H1/NP500
            # Stage-A members have finite s2, so masking s before top-25 std is bit-exact offline and prevents
            # synthetic rescue s from distorting real Stage-A members' s_q!).
            z_s2 = np.where(s2_is_null, 0.0, z_s2)
            z_q = self._within_formula_neg_gap(work, "q", clip_lo=-6.0)
            z_pmi = self._within_formula_neg_gap(work, "pmi", clip_lo=-6.0)
            z_s2_f = self._within_formula_neg_gap(work, base_col, clip_lo=-6.0)
            s_q = (
                self._top25_neg_gap(work, "s", clip_lo=-8.0, valid_mask=~s2_is_null)
                if "s" in work.columns
                else np.zeros(work.height, dtype=np.float64)
            )
            s_q = np.where(s2_is_null, 0.0, s_q)
        else:
            z_q = z_within_group(work, "q", group=("qid", "formula"), clip_val=5.0)
            z_pmi = z_within_group(work, "pmi", group=("qid", "formula"), clip_val=5.0)
            z_s2_f = np.zeros(work.height, dtype=np.float64)
            s_q = np.zeros(work.height, dtype=np.float64)
        R_c2 = query_c2_reliability_features(work, ref_col=anchor_col)
        if self.use_r5_corr_pq_q:
            top20 = (
                work.select("qid", pl.col("q").cast(pl.Float64).fill_nan(None).alias("q"), pl.col("__p_phys_q").cast(pl.Float64).fill_nan(None).alias("__pq"))
                .sort(["qid", "__pq"], descending=[False, True], nulls_last=True)
                .group_by("qid", maintain_order=True)
                .head(20)
                .group_by("qid")
                .agg(__r4=(pl.corr("__pq", "q", method="spearman") / 0.25).clip(-3.0, 4.0).fill_null(0.0).fill_nan(0.0))
            )
            r4_col = work.select("qid").join(top20, on="qid", how="left", maintain_order="left")["__r4"].fill_null(0.0).to_numpy()
            R_c2 = np.column_stack([R_c2, r4_col]).astype(np.float64)
        if use_su_anchor:
            resid_phys = np.zeros(work.height, dtype=np.float64)
            resid_phys_q = np.zeros(work.height, dtype=np.float64)
        elif self.additive_phys:
            # Pure zero-mean unit-SD physics score on covered rows (0 on uncovered) WITHOUT subtracting z_s2_cov:
            # prevents net-negative s2 inversion under partial coverage when w_phys / w_phys_q >= 0.5!
            resid_phys = z_within_group(work, "__p_phys", group=("qid", "formula"), clip_val=4.0)
            resid_phys_q = (
                z_within_group(work, "__p_phys_q", group=("qid",), clip_val=4.0)
                if self.cross_formula_member
                else np.zeros(work.height, dtype=np.float64)
            )
        else:
            resid_phys = centered_residual_within_group(work, "__p_phys", ref_col=base_col, group=("qid", "formula"), clip_val=4.0)
            resid_phys_q = (
                centered_residual_within_group(work, "__p_phys_q", ref_col=base_col, group=("qid",), clip_val=4.0)
                if self.cross_formula_member
                else np.zeros(work.height, dtype=np.float64)
            )
        f0_gap_m = (
            compute_formula_gap(work, "f0", scale=5.0, clip_lo=-4.0, null_when_covered=-4.0 if use_cf12 else 0.0)
            if self.cross_formula_member
            else np.zeros(work.height, dtype=np.float64)
        )
        if use_cf12 and bool(s2_is_null.any()) and "fh_logp" in work.columns:
            # Live >10ppm FormulaHead-rescued DB rows lack Stage-A f0; neutralize f0_gap_m when fh_logp is finite.
            fh_ok = work["fh_logp"].cast(pl.Float64).is_finite().fill_null(False).to_numpy()
            f0_gap_m = np.where(s2_is_null & fh_ok, 0.0, f0_gap_m)
        fh_gap_m = (
            compute_formula_gap(work, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=self.fh_null_gap)
            if self.cross_formula_member
            else np.zeros(work.height, dtype=np.float64)
        )
        resid_specuni = (
            np.zeros(work.height, dtype=np.float64)
            if use_su_anchor
            else centered_residual_within_group(work, "specuni_score", ref_col=base_col, clip_val=4.0)
        )
        resid_w5 = centered_residual_within_group(work, "w5_q", ref_col=base_col, clip_val=4.0)
        extra_vecs = []
        for c in self.extra_plugin_cols:
            if c.startswith("ionize_"):
                # Orthogonal weak Bayes factor: use pure zero-mean z_within_group (never subtract z_s2!)
                # gated on active multi-view variance and optional low incumbent margin.
                if c in work.columns:
                    z_c = z_within_group(work, c, clip_val=3.0)
                    c_std = (
                        work.select(
                            pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None)
                            .std()
                            .over("qid", "formula")
                            .fill_null(0.0)
                            .fill_nan(0.0)
                        )
                        .to_series()
                        .to_numpy()
                    )
                    active = c_std > 1e-4
                    gate = np.exp(-self.ionize_margin_gate * s2_grp_margin_z) if self.ionize_margin_gate > 0.0 else 1.0
                    r_c = np.where(active, gate * z_c, 0.0)
                else:
                    r_c = np.zeros(work.height, dtype=np.float64)
            elif c == "sd_neural_resid":
                # Native bag_spec_gate-gated comparative residual: center to exact zero mean on finite
                # rows within (qid, formula) (0.000-sigma partial-coverage bias, zero on unscored rows)
                # WITHOUT subtracting z_s2 and WITHOUT dividing by std (preserving bag_spec_gate!).
                if c in work.columns:
                    x = pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None)
                    r_c = (
                        work.select((x - x.mean().over("qid", "formula")).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0))
                        .to_series()
                        .to_numpy()
                    )
                else:
                    r_c = np.zeros(work.height, dtype=np.float64)
            elif c == "sd_copeland":
                # Comparative pairwise Copeland score: zero-mean within-formula standardized on finite rows
                # WITHOUT subtracting z_s2 so continuous s2 + s2_gap_z + c2 margins stay intact.
                if c in work.columns:
                    r_c = z_within_group(work, c, clip_val=3.5)
                else:
                    r_c = np.zeros(work.height, dtype=np.float64)
            elif c == "c1_prob":
                # C1PeakFormer v3 exact library match gated strictly at c1_min_prob=0.80 (Root Cause #2 fix)
                if c in work.columns:
                    c1v = work[c].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).to_numpy()
                    r_c = np.where(c1v >= 0.80, np.clip(c1v, 0.0, 1.0), 0.0)
                else:
                    r_c = np.zeros(work.height, dtype=np.float64)
            else:
                r_c = centered_residual_within_group(work, c, ref_col=base_col, clip_val=4.0)
            extra_vecs.append(r_c)
        P_extra = (
            np.column_stack(extra_vecs)
            if extra_vecs
            else np.zeros((work.height, 0), dtype=np.float64)
        )
        return {
            "p_phys": p_phys,
            "z_s2": z_s2,
            "s2_gap_z": s2_gap_z,
            "z_q": z_q,
            "z_pmi": z_pmi,
            "R_c2": R_c2,
            "resid_phys": resid_phys,
            "resid_phys_q": resid_phys_q,
            "f0_gap_m": f0_gap_m,
            "fh_gap_m": fh_gap_m,
            "resid_specuni": resid_specuni,
            "resid_w5": resid_w5,
            "z_s2_f": z_s2_f,
            "s_q": s_q,
            "P_extra": P_extra,
        }

    def score_listed(self, listed: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(u_listed, w_c2_per_row, p_phys_per_row)``."""
        u, w_c2, p_phys, _ = self.score_listed_with_gate(listed)
        return u, w_c2, p_phys

    def score_listed_with_gate(self, listed: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(u_listed, w_c2_per_row, p_phys_per_row, g_c2_per_row)``."""
        assert_no_forbidden_features(listed.columns, context="arm1-score-listed")
        d = self._design_listed(listed)
        g = _sigmoid(self.gate_bias + d["R_c2"] @ np.asarray(self.gate_weights, dtype=np.float64))
        w_c2 = self.w_c2_lo + (self.w_c2_hi - self.w_c2_lo) * g
        c2_sig = self.alpha_q * d["z_q"] + (1.0 - self.alpha_q) * d["z_pmi"]
        u = (
            d["z_s2"]
            + self.w_s2_gap_z * d["s2_gap_z"]
            + w_c2 * c2_sig
            + self.w_phys * d["resid_phys"]
            + self.w_specuni * d["resid_specuni"]
            + self.w_w5 * d["resid_w5"]
        )
        if self.cross_formula_member:
            u = (
                u
                + (self.w_phys_q + self.w_pq_ood * (1.0 - g)) * d["resid_phys_q"]
                + self.w_f0_m * d["f0_gap_m"]
                + self.w_fh_m * d["fh_gap_m"]
                + self.w_s2_f * d["z_s2_f"]
                + self.w_s_q * d["s_q"]
            )
        elif self.w_pq_ood != 0.0:
            u = u + self.w_pq_ood * (1.0 - g) * d["resid_phys"]
        if len(self.extra_plugin_weights):
            u = u + d["P_extra"] @ np.asarray(self.extra_plugin_weights, dtype=np.float64)
        return u, w_c2, d["p_phys"], g

    def apply_to_slots(
        self,
        slots: pl.DataFrame,
        slotfill_weights: slotfill.Weights,
        *,
        upgrade_hypotheses: bool = True,
        member_only_within_formula: bool = True,
    ) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, dict[str, float]]:
        """Apply Arm 1 to a v7-fix slot table.

        Returns ``(mod_slots, final_scores, hyp_m_scores, diagnostics)``.
        """
        assert_no_forbidden_features(slots.columns, context="arm1-apply-slots")
        if slots.is_empty():
            empty_arr = np.zeros(0, dtype=np.float64)
            mod_empty = slots.with_columns(
                pl.Series("__p_phys_q", empty_arr, dtype=pl.Float64),
                pl.Series("__u_member", empty_arr, dtype=pl.Float64),
                pl.Series("__g_c2", empty_arr, dtype=pl.Float64),
            )
            return mod_empty, empty_arr, empty_arr, {"w_c2_p10": 0.0, "w_c2_p50": 0.0, "w_c2_p90": 0.0, "w_c2_mean": 0.0}
        if self.cross_formula_member and member_only_within_formula:
            # Score strictly on member rows so cross-formula z-stats and max(f0/fh) match member fit!
            score_mask = ((~slots["written"]) & slots["member"]).to_numpy()
        else:
            score_mask = (~slots["written"]).to_numpy()
        listed_mask = (~slots["written"]).to_numpy()
        scored_sub = slots.filter(pl.Series(score_mask))
        if scored_sub.is_empty():
            u_scored = np.zeros(0, dtype=np.float64)
            w_c2_listed = np.zeros(0, dtype=np.float64)
            g_scored = np.zeros(0, dtype=np.float64)
        else:
            u_scored, w_c2_listed, _, g_scored = self.score_listed_with_gate(scored_sub)
        # Cross-formula query-level physics score for hypothesis ranking & cross-channel Arm2 features
        if self.score_written_hyp_phys:
            full_p_phys_q = self.physics_model.score(slots, group=("qid",))
        else:
            listed = slots.filter(pl.Series(listed_mask))
            full_p_phys_q = np.full(slots.height, np.nan, dtype=np.float64)
            if not listed.is_empty():
                full_p_phys_q[listed_mask] = self.physics_model.score(listed, group=("qid",))

        full_within = np.zeros(slots.height, dtype=np.float64)
        full_within[score_mask] = u_scored
        full_u_member = np.full(slots.height, np.nan, dtype=np.float64)
        full_u_member[score_mask] = u_scored
        full_g_c2 = np.full(slots.height, 0.5, dtype=np.float64)
        full_g_c2[score_mask] = g_scored

        # Optional v12 WF+CF OOD-adaptive blend: preserves exact WF precision on in-domain W1 C1 / NP500
        # while delegating smoothly to CF on OOD queries & FormulaHead rescues.
        if self.wf_anchor_model is not None and self.cross_formula_member and bool(score_mask.any()):
            wf_anc = Arm1WithinFormulaModel.from_dict(self.wf_anchor_model)
            wf_mask = (~slots["written"]).to_numpy()
            full_wf_u = np.zeros(slots.height, dtype=np.float64)
            if bool(wf_mask.any()):
                u_wf_anc, _, _, _ = wf_anc.score_listed_with_gate(slots.filter(pl.Series(wf_mask)))
                full_wf_u[wf_mask] = u_wf_anc
            mod_wf = within_formula_reorder_slots(
                slots,
                full_wf_u,
                rank_cols=("release", "s"),
                member_only=member_only_within_formula,
                group=("qid", "formula"),
            )
            wf_rel = mod_wf["release"].cast(pl.Float64).fill_null(-500.0).fill_nan(-500.0).to_numpy()
            wf_log = -np.log(np.clip(-wf_rel, 1.0, 500.0))
            mem_sub = slots.filter(pl.Series(score_mask)).select("qid").with_columns(
                pl.Series("__wf", wf_log[score_mask]),
                pl.Series("__cf", u_scored),
            )
            wf_z = self._top25_neg_gap(mem_sub, "__wf", clip_lo=-8.0)
            cf_z = self._top25_neg_gap(mem_sub, "__cf", clip_lo=-8.0)
            w_cf = np.clip(float(self.cf_blend_base) + float(self.cf_blend_ood) * (1.0 - g_scored), 0.0, 1.0)
            # Live FormulaHead-rescued DB rows (s2 is NULL) lack a valid Stage-A release rank; delegate 100% to CF.
            base_c = self.base_anchor_col if (self.base_anchor_col in scored_sub.columns) else "s2"
            if base_c in scored_sub.columns:
                resc_s2_null = (
                    scored_sub[base_c].cast(pl.Float64).is_null() | scored_sub[base_c].cast(pl.Float64).is_nan()
                ).to_numpy()
                if bool(resc_s2_null.any()):
                    w_cf = np.where(resc_s2_null, 1.0, w_cf)
            u_blend = (1.0 - w_cf) * wf_z + w_cf * cf_z
            full_within[score_mask] = u_blend
            full_u_member[score_mask] = u_blend

        reorder_grp: tuple[str, ...] = ("qid",) if self.cross_formula_member else ("qid", "formula")
        mod_base = (
            within_formula_reorder_slots(
                slots,
                full_within,
                rank_cols=("release", "s"),
                member_only=member_only_within_formula,
                group=reorder_grp,
            )
            if bool(score_mask.any())
            else slots
        )
        mod = mod_base.with_columns(
            pl.Series("__p_phys_q", full_p_phys_q),
            pl.Series("__u_member", full_u_member),
            pl.Series("__g_c2", full_g_c2),
        )
        if "f0" in mod.columns:
            mod = mod.with_columns(
                pl.when(pl.col("f0").cast(pl.Float64).is_finite())
                .then(pl.col("f0").cast(pl.Float64))
                .otherwise(None)
                .alias("f0")
            )
        mod_for_sf = mod.with_columns(pl.Series("__arm1_rid", np.arange(slots.height, dtype=np.int64)))

        feat = slotfill.features(mod_for_sf)
        m_base = slotfill.score(feat, slotfill_weights)
        hyp = feat["hyp"].to_numpy()
        if upgrade_hypotheses:
            m = m_base.copy()
            if self.null_safe_f0:
                fg_x = pl.when(pl.col("f0_gap").is_finite()).then(pl.col("f0_gap").cast(pl.Float64)).otherwise(None)
                fr_x = pl.when(pl.col("f0_rank").is_finite()).then(pl.col("f0_rank").cast(pl.Float64)).otherwise(None)
                f0_gap = (
                    feat.select(
                        pl.when(fg_x.is_not_null())
                        .then(fg_x)
                        .when(fg_x.is_not_null().any().over("qid"))
                        .then(fg_x.min().over("qid").clip(-4.0, 0.0))
                        .otherwise(0.0)
                        .fill_null(0.0)
                        .fill_nan(0.0)
                    )
                    .to_series()
                    .to_numpy()
                )
                f0_rank = (
                    feat.select(
                        pl.when(fr_x.is_not_null())
                        .then(fr_x)
                        .when(fr_x.is_not_null().any().over("qid"))
                        .then(fr_x.max().over("qid"))
                        .otherwise(0.0)
                        .fill_null(0.0)
                        .fill_nan(0.0)
                    )
                    .to_series()
                    .to_numpy()
                )
            else:
                f0_gap = feat["f0_gap"].fill_null(0.0).fill_nan(0.0).to_numpy()
                f0_rank = feat["f0_rank"].fill_null(0.0).fill_nan(0.0).to_numpy()
            m = m + self.hyp_f0_extra * f0_gap + self.hyp_f0_rank_extra * f0_rank
            if self.hyp_fh_weight != 0.0 and "fh_logp" in feat.columns:
                fh_gap_all = compute_formula_gap(feat, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=self.fh_null_gap)
                m = m + self.hyp_fh_weight * fh_gap_all
            if (self.hyp_phys_weight != 0.0 or self.hyp_specuni_weight != 0.0) and hyp.any():
                # Compute strictly on hypothesis rows using query-level physics (exact train/serve parity!)
                hf = feat.filter(pl.Series(hyp))
                is_lh = (~hf["written"]).to_numpy()
                h_ref = self.base_anchor_col if (self.base_anchor_col in hf.columns) else "s2"
                if self.hyp_phys_weight != 0.0:
                    if self.score_written_hyp_phys:
                        r_p_h = z_within_group(hf, "__p_phys_q", group=("qid",), clip_val=3.5)
                        m[hyp] = m[hyp] + self.hyp_phys_weight * r_p_h
                    elif self.additive_phys and not self.centered_hyp_phys:
                        r_p_h = z_within_group(hf, "__p_phys_q", group=("qid",), clip_val=3.5)
                        m[hyp] = m[hyp] + np.where(is_lh, self.hyp_phys_weight * r_p_h, 0.0)
                    else:
                        r_p_h = centered_residual_within_group(hf, "__p_phys_q", ref_col=h_ref, group=("qid",), clip_val=3.5)
                        m[hyp] = m[hyp] + np.where(is_lh, self.hyp_phys_weight * r_p_h, 0.0)
                if self.hyp_specuni_weight != 0.0 and "specuni_score" in hf.columns:
                    r_su_h = centered_residual_within_group(hf, "specuni_score", ref_col=h_ref, group=("qid",), clip_val=3.5)
                    m[hyp] = m[hyp] + np.where(is_lh, self.hyp_specuni_weight * r_su_h, 0.0)
        else:
            m = m_base

        filled = slotfill.refill(feat["qid"].to_numpy(), feat["release"].to_numpy(), hyp, np.where(hyp, m, np.nan))
        feat = feat.with_columns(
            __slot_fill=pl.Series(filled),
            __m=pl.Series(np.where(hyp, m, np.nan)),
        )
        aligned = pl.DataFrame({"__arm1_rid": np.arange(slots.height, dtype=np.int64)}).join(
            feat.select("__arm1_rid", "__slot_fill", "__m"),
            on="__arm1_rid",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if len(w_c2_listed):
            diag = {
                "w_c2_p10": float(np.quantile(w_c2_listed, 0.10)),
                "w_c2_p50": float(np.quantile(w_c2_listed, 0.50)),
                "w_c2_p90": float(np.quantile(w_c2_listed, 0.90)),
                "w_c2_mean": float(np.mean(w_c2_listed)),
            }
        else:
            diag = {"w_c2_p10": 0.0, "w_c2_p50": 0.0, "w_c2_p90": 0.0, "w_c2_mean": 0.0}
        return mod, aligned["__slot_fill"].to_numpy(), aligned["__m"].to_numpy(), diag

    @classmethod
    def fit(
        cls,
        slots: pl.DataFrame,
        truth_mask: np.ndarray,
        owners: pl.DataFrame,
        *,
        physics_model: PurePhysicsModel,
        slotfill_weights: slotfill.Weights,
        extra_plugin_cols: Sequence[str] = (),
        l2: float = 0.05,
        l2_gate: float = 0.10,
        hyp_l2: float = 0.15,
        use_class_weights: bool = True,
        fit_hyp_upgrade: bool = True,
        ionize_margin_gate: float = 0.0,
        fit_direct_specuni: bool = False,
        specuni_anchor: bool = False,
        base_anchor_col: str = "s2",
        cross_formula_member: bool = False,
        fh_null_gap: float = -4.0,
        fit_hyp_fh: bool = False,
        null_safe_f0: bool = False,
        additive_phys: bool = False,
        centered_hyp_phys: bool = False,
        score_written_hyp_phys: bool = False,
        use_r5_corr_pq_q: bool = False,
        fit_pq_ood: bool = False,
        cf_v12_mode: bool = False,
        wf_anchor_model: dict | None = None,
        cf_blend_base: float = 0.0,
        cf_blend_ood: float = 0.0,
    ) -> Arm1WithinFormulaModel:
        """Fit Arm 1 strictly on W1 held-fold training rows (exact listwise softmax NLL)."""
        assert_no_forbidden_features(slots.columns, context="arm1-fit")
        if cross_formula_member:
            listed_mask = ((~slots["written"]) & slots["member"]).to_numpy()
        else:
            listed_mask = (~slots["written"]).to_numpy()
        listed = slots.filter(pl.Series(listed_mask))
        t_listed = truth_mask[listed_mask].astype(bool)
        extra_cols = tuple(c for c in extra_plugin_cols if c in listed.columns)
        use_direct_su = bool(fit_direct_specuni and (not specuni_anchor) and ("specuni_score" in listed.columns))
        has_fh_col = bool(cross_formula_member and ("fh_logp" in listed.columns))

        q_weights: dict[int, float] = {}
        if use_class_weights and "cls" in owners.columns:
            cls_counts = owners.group_by("cls").len().to_dict(as_series=False)
            cnt_map = dict(zip(cls_counts["cls"], cls_counts["len"], strict=True))
            for qid, c in owners.select("qid", "cls").iter_rows():
                q_weights[int(qid)] = CLASS_MIX_WEIGHTS.get(c, 0.33) / max(1, cnt_map.get(c, 1)) * owners.height
        else:
            for qid in owners["qid"].to_list():
                q_weights[int(qid)] = 1.0

        n_gate = 5 if use_r5_corr_pq_q else 4
        dummy = cls(
            0.2, 0.5, 2.0, 0.75, 0.0, tuple([0.3] * n_gate), 0.7, 0.3,
            extra_cols, tuple(0.0 for _ in extra_cols), physics_model,
            ionize_margin_gate=ionize_margin_gate,
            specuni_anchor=specuni_anchor,
            base_anchor_col=base_anchor_col,
            cross_formula_member=cross_formula_member,
            fh_null_gap=fh_null_gap,
            additive_phys=additive_phys,
            centered_hyp_phys=centered_hyp_phys,
            score_written_hyp_phys=score_written_hyp_phys,
            use_r5_corr_pq_q=use_r5_corr_pq_q,
            cf_v12_mode=cf_v12_mode,
        )
        d = dummy._design_listed(listed)

        # Group contiguous blocks: ("qid",) for cross-formula member scoring, ("qid", "formula") for strict within-formula
        if cross_formula_member:
            order = listed.select("qid").with_row_index("__pos").sort(["qid"])["__pos"].to_numpy()
            qid_o = listed["qid"].to_numpy()[order]
            t_o = t_listed[order]
            starts, ends, t_idx, g_w = [], [], [], []
            n = len(order)
            i = 0
            while i < n:
                j = i + 1
                qi = qid_o[i]
                while j < n and qid_o[j] == qi:
                    j += 1
                if j - i >= 2:
                    hits = np.flatnonzero(t_o[i:j])
                    if len(hits) >= 1:
                        w_q = q_weights.get(int(qi), 0.0)
                        if w_q > 0.0:
                            starts.append(i)
                            ends.append(j)
                            t_idx.append(int(hits[0]))
                            g_w.append(w_q)
                i = j
        else:
            order = (
                listed.select("qid", "formula")
                .with_row_index("__pos")
                .sort(["qid", "formula"])["__pos"]
                .to_numpy()
            )
            qid_o = listed["qid"].to_numpy()[order]
            form_o = listed["formula"].to_numpy()[order]
            t_o = t_listed[order]

            starts, ends, t_idx, g_w = [], [], [], []
            n = len(order)
            i = 0
            while i < n:
                j = i + 1
                qi, fi = qid_o[i], form_o[i]
                while j < n and qid_o[j] == qi and form_o[j] == fi:
                    j += 1
                if j - i >= 2:
                    hits = np.flatnonzero(t_o[i:j])
                    if len(hits) >= 1:
                        w_q = q_weights.get(int(qi), 0.0)
                        if w_q > 0.0:
                            starts.append(i)
                            ends.append(j)
                            t_idx.append(int(hits[0]))
                            g_w.append(w_q)
                i = j

        act = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends, strict=True)])
        new_starts = np.zeros(len(starts), dtype=np.int64)
        new_ends = np.zeros(len(ends), dtype=np.int64)
        cur = 0
        for g in range(len(starts)):
            ln = int(ends[g] - starts[g])
            new_starts[g] = cur
            new_ends[g] = cur + ln
            cur += ln
        t_a = np.asarray(t_idx, dtype=np.int64)
        w_a = np.asarray(g_w, dtype=np.float64)

        idx_a = order[act]
        z_s2_a = d["z_s2"][idx_a]
        s2_gap_a = d["s2_gap_z"][idx_a]
        z_q_a = d["z_q"][idx_a]
        z_pmi_a = d["z_pmi"][idx_a]
        R_a = d["R_c2"][idx_a]
        r_phys_a = d["resid_phys"][idx_a]
        r_phys_q_a = d["resid_phys_q"][idx_a]
        f0_m_a = d["f0_gap_m"][idx_a]
        fh_m_a = d["fh_gap_m"][idx_a]
        r_su_a = d["resid_specuni"][idx_a] if use_direct_su else np.zeros_like(r_phys_a)
        r_w5_a = d["resid_w5"][idx_a]
        z_s2_f_a = d["z_s2_f"][idx_a]
        s_q_a = d["s_q"][idx_a]
        P_ext_a = d["P_extra"][idx_a]
        n_ext = P_ext_a.shape[1]
        use_cf12_fit = bool(cf_v12_mode and cross_formula_member and not specuni_anchor)
        use_pq_ood = bool(fit_pq_ood and not specuni_anchor)
        pq_ood_vec = r_phys_q_a if cross_formula_member else r_phys_a

        # Parameter layout:
        # [0]=temp_scale, [1]=w_s2_gap_z, [2]=w_c2_lo, [3]=w_c2_span, [4]=alpha_q,
        # [5]=gate_bias, [6..6+n_gate]=gate_w(4 or 5),
        # [g_end+0]=w_phys, [g_end+1]=w_w5, [g_end+2]=w_specuni,
        # [g_end+3]=w_phys_q, [g_end+4]=w_f0_m, [g_end+5]=w_fh_m,
        # [g_end+6]=w_pq_ood, [g_end+7]=w_s2_f, [g_end+8]=w_s_q,
        # [g_end+9..]=extra_plugin_weights
        g_end = 6 + n_gate
        i_phys = g_end
        i_w5 = g_end + 1
        i_su = g_end + 2
        i_pq = g_end + 3
        i_f0 = g_end + 4
        i_fh = g_end + 5
        i_pqo = g_end + 6
        i_s2f = g_end + 7
        i_sq = g_end + 8
        i_ext = g_end + 9

        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            temp = p[0]
            w_gap, w_lo, w_span, alpha_q = p[1], p[2], p[3], p[4]
            g_b = p[5]
            g_w_vec = p[6:g_end]
            w_phys, w_w5, w_su = p[i_phys], p[i_w5], p[i_su]
            w_pq, w_f0m, w_fhm = p[i_pq], p[i_f0], p[i_fh]
            w_pqo, w_s2f, w_sq = p[i_pqo], p[i_s2f], p[i_sq]
            ext_w = p[i_ext:]

            g = _sigmoid(g_b + R_a @ g_w_vec)
            w_c2 = w_lo + w_span * g
            c2_sig = alpha_q * z_q_a + (1.0 - alpha_q) * z_pmi_a
            u = (
                z_s2_a
                + w_gap * s2_gap_a
                + w_c2 * c2_sig
                + w_phys * r_phys_a
                + w_su * r_su_a
                + w_w5 * r_w5_a
                + w_pq * r_phys_q_a
                + w_f0m * f0_m_a
                + w_fhm * fh_m_a
                + w_pqo * (1.0 - g) * pq_ood_vec
                + w_s2f * z_s2_f_a
                + w_sq * s_q_a
                + (P_ext_a @ ext_w if n_ext else 0.0)
            )
            logits = temp * u
            nll, dL = _group_softmax_nll_and_grad(logits, new_starts, new_ends, t_a, w_a)
            dU = temp * dL

            grad = np.zeros_like(p)
            grad[0] = float(np.dot(dL, u))
            grad[1] = float(np.dot(dU, s2_gap_a))
            grad[2] = float(np.dot(dU, c2_sig))
            grad[3] = float(np.dot(dU, g * c2_sig))
            grad[4] = float(np.dot(dU, w_c2 * (z_q_a - z_pmi_a)))
            d_glogit = dU * (w_span * c2_sig - w_pqo * pq_ood_vec) * g * (1.0 - g)
            grad[5] = float(d_glogit.sum())
            grad[6:g_end] = R_a.T @ d_glogit
            grad[i_phys] = float(np.dot(dU, r_phys_a))
            grad[i_w5] = float(np.dot(dU, r_w5_a))
            grad[i_su] = float(np.dot(dU, r_su_a))
            grad[i_pq] = float(np.dot(dU, r_phys_q_a))
            grad[i_f0] = float(np.dot(dU, f0_m_a))
            grad[i_fh] = float(np.dot(dU, fh_m_a))
            grad[i_pqo] = float(np.dot(dU, (1.0 - g) * pq_ood_vec))
            grad[i_s2f] = float(np.dot(dU, z_s2_f_a))
            grad[i_sq] = float(np.dot(dU, s_q_a))
            if n_ext:
                grad[i_ext:] = P_ext_a.T @ dU

            # Mild L2 prior centered on natural uninformative monotone anchor (zero H1/NP500 constants)
            w5_prior = 0.1 if float(np.max(np.abs(r_w5_a))) > 0.0 else 0.0
            phys_prior = 0.0 if specuni_anchor else (0.2 if use_cf12_fit else 0.4)
            su_prior = 0.4 if use_direct_su else 0.0
            pq_prior = (0.5 if use_cf12_fit else 0.8) if (cross_formula_member and not specuni_anchor) else 0.0
            f0m_prior = 0.2 if cross_formula_member else 0.0
            fhm_prior = (0.4 if use_cf12_fit else 0.2) if has_fh_col else 0.0
            pqo_prior = 0.3 if use_pq_ood else 0.0
            s2f_prior = 0.3 if use_cf12_fit else 0.0
            sq_prior = 0.3 if use_cf12_fit else 0.0
            gate_prior = [0.3, 0.3, 0.3, 0.2] + ([0.25] if use_r5_corr_pq_q else [])
            prior = np.array(
                [
                    1.0, 0.2, 0.3 if use_cf12_fit else 0.5, 1.5, 0.85, 0.0,
                    *gate_prior,
                    phys_prior, w5_prior, su_prior, pq_prior, f0m_prior, fhm_prior,
                    pqo_prior, s2f_prior, sq_prior,
                ]
                + [0.0] * n_ext
            )
            reg = np.full_like(p, l2)
            reg[5:g_end] = l2_gate
            diff = p - prior
            loss = nll + 0.5 * float(np.sum(reg * diff * diff))
            grad += reg * diff
            return loss, grad

        gate_x0 = [0.3, 0.3, 0.3, 0.2] + ([0.25] if use_r5_corr_pq_q else [])
        x0 = np.array(
            [
                1.0, 0.2, 0.3 if use_cf12_fit else 0.5, 1.5, 0.85, 0.0,
                *gate_x0,
                0.0 if specuni_anchor else (0.2 if use_cf12_fit else 0.4),
                0.1,
                0.4 if use_direct_su else 0.0,
                (0.5 if use_cf12_fit else 0.8) if (cross_formula_member and not specuni_anchor) else 0.0,
                0.2 if cross_formula_member else 0.0,
                (0.4 if use_cf12_fit else 0.2) if has_fh_col else 0.0,
                0.3 if use_pq_ood else 0.0,
                0.3 if use_cf12_fit else 0.0,
                0.3 if use_cf12_fit else 0.0,
            ]
            + [0.0] * n_ext,
            dtype=np.float64,
        )
        bounds = (
            [
                (0.2, 5.0),   # temp
                (0.0, 1.0),   # w_s2_top_margin (top-1 only)
                (0.0, 2.0),   # w_c2_lo (unclamped OOD floor)
                (0.0, 3.5 if use_cf12_fit else 2.5),   # w_c2_span >= 0
                (0.5, 1.0),   # alpha_q
                (-4.0, 4.0),  # gate_bias
            ]
            + [(0.0, 2.5)] * n_gate
            + [
                (0.0, 0.0) if specuni_anchor else (0.0, 2.5),   # w_phys >= 0
                (0.0, 1.0),   # w_w5 >= 0
                (0.0, 2.5) if use_direct_su else (0.0, 0.0),    # w_specuni >= 0
                (0.0, 3.5) if (cross_formula_member and not specuni_anchor) else (0.0, 0.0),  # w_phys_q >= 0
                (0.0, 1.5) if cross_formula_member else (0.0, 0.0),                           # w_f0_m >= 0
                (0.0, 2.0 if use_cf12_fit else 1.5) if has_fh_col else (0.0, 0.0),            # w_fh_m >= 0
                (0.0, 2.5) if use_pq_ood else (0.0, 0.0),                                     # w_pq_ood >= 0
                (0.0, 2.0) if use_cf12_fit else (0.0, 0.0),                                   # w_s2_f >= 0
                (0.0, 2.0) if use_cf12_fit else (0.0, 0.0),                                   # w_s_q >= 0
            ]
            + [(0.0, 3.0 if use_cf12_fit else 2.0)] * n_ext
        )

        res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
        p = res.x
        model_1a = cls(
            w_s2_gap_z=float(p[1]),
            w_c2_lo=float(p[2]),
            w_c2_hi=float(p[2] + p[3]),
            alpha_q=float(p[4]),
            gate_bias=float(p[5]),
            gate_weights=tuple(float(v) for v in p[6:g_end]),
            w_phys=float(p[i_phys]),
            w_w5=float(p[i_w5]),
            extra_plugin_cols=extra_cols,
            extra_plugin_weights=tuple(float(v) for v in p[i_ext:]),
            physics_model=physics_model,
            ionize_margin_gate=ionize_margin_gate,
            w_specuni=float(p[i_su]),
            specuni_anchor=specuni_anchor,
            base_anchor_col=base_anchor_col,
            cross_formula_member=cross_formula_member,
            w_phys_q=float(p[i_pq]),
            w_f0_m=float(p[i_f0]),
            w_fh_m=float(p[i_fh]),
            fh_null_gap=fh_null_gap,
            null_safe_f0=null_safe_f0,
            additive_phys=additive_phys,
            centered_hyp_phys=centered_hyp_phys,
            score_written_hyp_phys=score_written_hyp_phys,
            use_r5_corr_pq_q=use_r5_corr_pq_q,
            w_pq_ood=float(p[i_pqo]),
            cf_v12_mode=cf_v12_mode,
            w_s2_f=float(p[i_s2f]),
            w_s_q=float(p[i_sq]),
            wf_anchor_model=wf_anchor_model,
            cf_blend_base=float(cf_blend_base),
            cf_blend_ood=float(cf_blend_ood),
        )
        if not fit_hyp_upgrade:
            return model_1a

        # Arm 1b: mask-robust hypothesis upgrade (F0 + FormulaHead + PurePhysics residual on hypotheses)
        mod, _, _, _ = model_1a.apply_to_slots(
            slots, slotfill_weights, upgrade_hypotheses=False, member_only_within_formula=True
        )
        mod_fit_sf = mod
        if "f0" in mod_fit_sf.columns:
            mod_fit_sf = mod_fit_sf.with_columns(
                pl.when(pl.col("f0").cast(pl.Float64).is_finite())
                .then(pl.col("f0").cast(pl.Float64))
                .otherwise(None)
                .alias("f0")
            )
        feat = slotfill.features(mod_fit_sf)
        t_df = slots.select("qid", "ik14").with_columns(pl.Series("__true", truth_mask.astype(bool)))
        feat = feat.join(t_df, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
        m_base = slotfill.score(feat, slotfill_weights)
        hyp_mask = feat["hyp"].to_numpy()
        hf = feat.filter(pl.Series(hyp_mask))
        hm_base = m_base[hyp_mask]
        ht = hf["__true"].fill_null(False).to_numpy()
        if null_safe_f0:
            fg_x = pl.when(pl.col("f0_gap").is_finite()).then(pl.col("f0_gap").cast(pl.Float64)).otherwise(None)
            fr_x = pl.when(pl.col("f0_rank").is_finite()).then(pl.col("f0_rank").cast(pl.Float64)).otherwise(None)
            h_f0_gap = (
                feat.select(
                    pl.when(fg_x.is_not_null())
                    .then(fg_x)
                    .when(fg_x.is_not_null().any().over("qid"))
                    .then(fg_x.min().over("qid").clip(-4.0, 0.0))
                    .otherwise(0.0)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                )
                .to_series()
                .to_numpy()[hyp_mask]
            )
            h_f0_rank = (
                feat.select(
                    pl.when(fr_x.is_not_null())
                    .then(fr_x)
                    .when(fr_x.is_not_null().any().over("qid"))
                    .then(fr_x.max().over("qid"))
                    .otherwise(0.0)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                )
                .to_series()
                .to_numpy()[hyp_mask]
            )
        else:
            h_f0_gap = hf["f0_gap"].fill_null(0.0).fill_nan(0.0).to_numpy()
            h_f0_rank = hf["f0_rank"].fill_null(0.0).fill_nan(0.0).to_numpy()
        is_lh = (~hf["written"]).to_numpy()
        h_ref = base_anchor_col if (base_anchor_col in hf.columns) else "s2"
        if score_written_hyp_phys:
            r_p = z_within_group(hf, "__p_phys_q", group=("qid",), clip_val=3.5)
            r_p_applied = r_p
        elif additive_phys and not centered_hyp_phys:
            r_p = z_within_group(hf, "__p_phys_q", group=("qid",), clip_val=3.5)
            r_p_applied = np.where(is_lh, r_p, 0.0)
        else:
            r_p = centered_residual_within_group(hf, "__p_phys_q", ref_col=h_ref, group=("qid",), clip_val=3.5)
            r_p_applied = np.where(is_lh, r_p, 0.0)
        use_hyp_su = bool(fit_direct_specuni and ("specuni_score" in hf.columns))
        r_su = (
            centered_residual_within_group(hf, "specuni_score", ref_col=h_ref, group=("qid",), clip_val=3.5)
            if use_hyp_su
            else np.zeros(hf.height, dtype=np.float64)
        )
        use_hyp_fh = bool(fit_hyp_fh and ("fh_logp" in feat.columns))
        if use_hyp_fh:
            fh_all = compute_formula_gap(feat, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=fh_null_gap)
            h_fh_gap = fh_all[hyp_mask]
        else:
            h_fh_gap = np.zeros(hf.height, dtype=np.float64)
        H_mat = np.column_stack([h_f0_gap, h_f0_rank, r_p_applied, np.where(is_lh, r_su, 0.0), h_fh_gap])

        hqid = hf["qid"].to_numpy()
        h_starts, h_ends, h_t, h_w = [], [], [], []
        nh = len(hqid)
        i = 0
        while i < nh:
            j = i + 1
            while j < nh and hqid[j] == hqid[i]:
                j += 1
            if j - i >= 2:
                hits = np.flatnonzero(ht[i:j])
                if len(hits) >= 1:
                    h_starts.append(i)
                    h_ends.append(j)
                    h_t.append(int(hits[0]))
                    h_w.append(1.0)
            i = j

        if not h_starts:
            return model_1a

        hs_a = np.asarray(h_starts, dtype=np.int64)
        he_a = np.asarray(h_ends, dtype=np.int64)
        ht_a = np.asarray(h_t, dtype=np.int64)
        hw_a = np.asarray(h_w, dtype=np.float64)

        def hyp_obj(hp: np.ndarray) -> tuple[float, np.ndarray]:
            logits = hm_base + H_mat @ hp
            nll, dL = _group_softmax_nll_and_grad(logits, hs_a, he_a, ht_a, hw_a)
            loss = nll + 0.5 * hyp_l2 * float(np.dot(hp, hp))
            grad = H_mat.T @ dL + hyp_l2 * hp
            return loss, grad

        hx0 = np.array([0.12, -0.25, 0.40, 0.40 if use_hyp_su else 0.0, 0.25 if use_hyp_fh else 0.0], dtype=np.float64)
        hbounds = [
            (0.0, 1.0),
            (-1.5, 0.0),
            (0.0, 2.0),
            (0.0, 2.0) if use_hyp_su else (0.0, 0.0),
            (0.0, 1.5) if use_hyp_fh else (0.0, 0.0),
        ]
        hres = minimize(hyp_obj, hx0, method="L-BFGS-B", jac=True, bounds=hbounds)
        hp = hres.x

        return cls(
            w_s2_gap_z=model_1a.w_s2_gap_z,
            w_c2_lo=model_1a.w_c2_lo,
            w_c2_hi=model_1a.w_c2_hi,
            alpha_q=model_1a.alpha_q,
            gate_bias=model_1a.gate_bias,
            gate_weights=model_1a.gate_weights,
            w_phys=model_1a.w_phys,
            w_w5=model_1a.w_w5,
            extra_plugin_cols=model_1a.extra_plugin_cols,
            extra_plugin_weights=model_1a.extra_plugin_weights,
            physics_model=model_1a.physics_model,
            hyp_f0_extra=float(hp[0]),
            hyp_f0_rank_extra=float(hp[1]),
            hyp_phys_weight=float(hp[2]),
            ionize_margin_gate=model_1a.ionize_margin_gate,
            w_specuni=model_1a.w_specuni,
            hyp_specuni_weight=float(hp[3]),
            specuni_anchor=model_1a.specuni_anchor,
            base_anchor_col=model_1a.base_anchor_col,
            cross_formula_member=model_1a.cross_formula_member,
            w_phys_q=model_1a.w_phys_q,
            w_f0_m=model_1a.w_f0_m,
            w_fh_m=model_1a.w_fh_m,
            fh_null_gap=model_1a.fh_null_gap,
            hyp_fh_weight=float(hp[4]),
            null_safe_f0=model_1a.null_safe_f0,
            additive_phys=model_1a.additive_phys,
            centered_hyp_phys=model_1a.centered_hyp_phys,
            score_written_hyp_phys=model_1a.score_written_hyp_phys,
            use_r5_corr_pq_q=model_1a.use_r5_corr_pq_q,
            w_pq_ood=model_1a.w_pq_ood,
            cf_v12_mode=model_1a.cf_v12_mode,
            w_s2_f=model_1a.w_s2_f,
            w_s_q=model_1a.w_s_q,
            wf_anchor_model=model_1a.wf_anchor_model,
            cf_blend_base=model_1a.cf_blend_base,
            cf_blend_ood=model_1a.cf_blend_ood,
        )


# ==============================================================================
# Pillar 3: Arm 2 — Cross-Channel Absence-Posterior Interleave
# ==============================================================================


class ChannelArrays(TypedDict):
    qid: np.ndarray
    hyp: np.ndarray
    rank_ch: np.ndarray
    gap_ch: np.ndarray
    X_pi: np.ndarray
    q_abs: pl.DataFrame


@dataclass(frozen=True)
class Arm2CrossChannelInterleave:
    """Calibrated cross-channel merger: ``(1 - pi(q)) * p^M_i`` vs ``pi(q) * p^H_j``.

    Mathematically guarantees strict within-member and within-hypothesis order preservation
    (via monotonic cumulative gap envelope along ``rank_ch``) for ANY input scores.
    Reads ONLY zero-library, scale-invariant, genuine-absence-safe query features for ``pi(q)``.

    ``use_post_slotfill_h1_rel`` chooses each channel's best release position instead
    of the reranked leader's position. It affects inc_slot1_hyp, inc_rank_adv and inc_g.
    Independently, ``first_non_null_p_absent`` allows a missing member leader's
    absence read to fall through to the next covered member in Arm 1 order.
    The optional SpecUni fallback is applied within each row before this choice.
    """

    tau_m: float
    gamma_m: float
    tau_h: float
    gamma_h: float
    pi_bias: float
    pi_weights: tuple[float, ...]
    pi_feature_names: tuple[str, ...] = (
        "inc_slot1_hyp",
        "inc_rank_adv",
        "f0_hm_gap",
        "e2e_p_absent_c",
        "s2_m1_margin_z",
        "h1_m_level",
    )
    channel_norm_k: int = 25
    anchor_col: str = "s2"
    use_post_slotfill_h1_rel: bool = False
    top_k_sd: int | None = None
    member_gap_col: str = "s"
    e2e_only_p_absent: bool = False
    first_non_null_p_absent: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Arm2CrossChannelInterleave:
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        # Older bundles encoded both decisions in one flag. Resolve it once so
        # changing the release policy on a loaded model keeps its absence read.
        values.setdefault("first_non_null_p_absent", values.get("use_post_slotfill_h1_rel", False))
        return cls(**values)

    @staticmethod
    def _monotone_envelope(df: pl.DataFrame, gap_col: str) -> np.ndarray:
        """Enforce non-increasing gap along sorted ``(qid, rank_ch)`` so within-channel order is strictly preserved."""
        qids = df["qid"].to_numpy()
        g = df[gap_col].fill_null(-6.0).fill_nan(-6.0).to_numpy().astype(np.float64, copy=True)
        n = len(qids)
        i = 0
        while i < n:
            j = i + 1
            qi = qids[i]
            while j < n and qids[j] == qi:
                j += 1
            g[i:j] = np.minimum.accumulate(g[i:j])
            i = j
        return g

    @classmethod
    def _extract_channel_arrays(
        cls,
        mod_slots: pl.DataFrame,
        arm1_scores: np.ndarray,
        hyp_m: np.ndarray,
        feature_names: Sequence[str],
        anchor_col: str = "s2",
        use_post_slotfill_h1_rel: bool = False,
        top_k_sd: int | None = None,
        member_gap_col: str = "s",
        e2e_only_p_absent: bool = False,
        first_non_null_p_absent: bool = False,
    ) -> ChannelArrays:
        n = mod_slots.height
        a_col = anchor_col if (anchor_col in mod_slots.columns) else "s2"
        mg_col = member_gap_col if (member_gap_col in mod_slots.columns) else "s"
        df = mod_slots.select(
            "qid",
            "ik14",
            "member",
            "written",
            pl.col("release").cast(pl.Float64).fill_nan(None).alias("release"),
            pl.col(mg_col).cast(pl.Float64).fill_nan(None).alias("s"),
            pl.col(a_col).cast(pl.Float64).fill_nan(None).alias("s2"),
            pl.when(pl.col("f0").cast(pl.Float64).is_finite())
            .then(pl.col("f0").cast(pl.Float64))
            .otherwise(None)
            .alias("f0"),
            (
                pl.col("fh_logp").cast(pl.Float64).fill_nan(None).alias("fh_logp")
                if "fh_logp" in mod_slots.columns
                else pl.lit(None, pl.Float64).alias("fh_logp")
            ),
            (
                pl.col("__p_phys_q").cast(pl.Float64).fill_nan(None).alias("__pq")
                if "__p_phys_q" in mod_slots.columns
                else pl.lit(None, pl.Float64).alias("__pq")
            ),
            (
                pl.col("__u_member").cast(pl.Float64).fill_nan(None).alias("__um")
                if "__u_member" in mod_slots.columns
                else pl.lit(None, pl.Float64).alias("__um")
            ),
            (
                pl.col("__g_c2").cast(pl.Float64).fill_nan(None).alias("__g_c2")
                if "__g_c2" in mod_slots.columns
                else pl.lit(0.5, pl.Float64).alias("__g_c2")
            ),
            pl.coalesce(
                [
                    pl.col(c).cast(pl.Float64).fill_nan(None)
                    for c in ("specuni_eff", "specuni_rag", "specuni_norag")
                    if c in mod_slots.columns
                ]
                or [pl.lit(None, pl.Float64)]
            ).alias("__su_rag"),
            (
                pl.col("specuni_norag").cast(pl.Float64).fill_nan(None).alias("__su_norag")
                if "specuni_norag" in mod_slots.columns
                else pl.lit(None, pl.Float64).alias("__su_norag")
            ),
            pl.coalesce(
                [
                    pl.col(c).cast(pl.Float64).fill_nan(None)
                    for c in ("e2e_score", "phys_e2e_tta")
                    if c in mod_slots.columns
                ]
                or [pl.lit(None, pl.Float64)]
            ).alias("__e2e"),
            (
                pl.col("c1_prob").cast(pl.Float64).fill_nan(None).alias("__c1_prob")
                if "c1_prob" in mod_slots.columns
                else pl.lit(None, pl.Float64).alias("__c1_prob")
            ),
            pl.coalesce(
                [
                    pl.col(c).cast(pl.Float64).fill_nan(None)
                    for c in (("e2e_p_absent",) if e2e_only_p_absent else ("e2e_p_absent", "specuni_p_absent"))
                    if c in mod_slots.columns
                ]
                or [pl.lit(None, pl.Float64)]
            ).alias("e2e_p_absent"),
        ).with_columns(
            pl.Series("__arm1", np.asarray(arm1_scores, dtype=np.float64)).fill_nan(None),
            pl.Series("__m", np.asarray(hyp_m, dtype=np.float64)).fill_nan(None),
            hyp=~pl.col("member") | pl.col("written"),
            __idx=pl.int_range(n),
        )

        # Within-channel 1-based ranks & strictly monotone scale-invariant gaps following Arm 1
        m_df = (
            df.filter(~pl.col("hyp"))
            .sort(["qid", "__arm1", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(rank_ch=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float64))
        )
        if top_k_sd is not None and top_k_sd > 1:
            m_sd_df = m_df.filter(pl.col("rank_ch") <= float(top_k_sd)).group_by("qid").agg(
                s_sd=pl.col("s").std().fill_null(1.0).replace(0.0, 1.0)
            )
            m_df = m_df.join(m_sd_df, on="qid", how="left", maintain_order="left").with_columns(
                s_sd=pl.col("s_sd").fill_null(1.0).replace(0.0, 1.0)
            )
        else:
            m_df = m_df.with_columns(s_sd=pl.col("s").std().over("qid").fill_null(1.0).replace(0.0, 1.0))
        m_df = m_df.with_columns(
            s_gap_ch=((pl.col("s") - pl.col("s").first().over("qid")) / pl.col("s_sd"))
            .clip(-6.0, 0.0)
            .fill_null(-6.0)
            .fill_nan(-6.0),
        )
        m_gap_mono = cls._monotone_envelope(m_df, "s_gap_ch")

        h_df = (
            df.filter("hyp")
            .sort(["qid", "__m", "release", "ik14"], descending=[False, True, True, False], nulls_last=True)
            .with_columns(
                rank_ch=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float64),
                m_sd=pl.col("__m").std().over("qid").fill_null(1.0).replace(0.0, 1.0),
            )
            .with_columns(
                m_gap_ch=((pl.col("__m") - pl.col("__m").first().over("qid")) / pl.col("m_sd"))
                .clip(-6.0, 0.0)
                .fill_null(-6.0)
                .fill_nan(-6.0),
            )
        )
        h_gap_mono = cls._monotone_envelope(h_df, "m_gap_ch")

        # Zero-library, scale-invariant query-level genuine-absence-safe features
        m_top = m_df.group_by("qid").agg(
            m1_rel=pl.col("release").max() if use_post_slotfill_h1_rel else pl.col("release").first(),
            m1_f0=pl.col("f0").first(),
            m1_fh=pl.col("fh_logp").first(),
            m1_s2=pl.col("s2").first(),
            m2_s2=pl.col("s2").slice(1, 1).first(),
            m_s2_sd=pl.col("s2").std().fill_null(1.0).replace(0.0, 1.0),
            m_max_s2=pl.col("s2").max(),
            m_max_pq=pl.col("__pq").max(),
            m1_pq=pl.col("__pq").first(),
            m2_pq=pl.col("__pq").slice(1, 1).first(),
            m_pq_sd=pl.col("__pq").std().fill_null(1.0).replace(0.0, 1.0),
            m1_um=pl.col("__um").first(),
            m2_um=pl.col("__um").slice(1, 1).first(),
            m_um_sd=pl.col("__um").std().fill_null(1.0).replace(0.0, 1.0),
            m_max_su=pl.col("__su_rag").max(),
            m1_su=pl.col("__su_rag").first(),
            m1_sunr=pl.col("__su_norag").first(),
            m1_e2e=pl.col("__e2e").first(),
            m_g_c2=pl.col("__g_c2").first(),
            m_max_c1=pl.col("__c1_prob").max(),
            m1_e2e_abs=(
                pl.col("e2e_p_absent").drop_nulls().first()
                if first_non_null_p_absent
                else pl.col("e2e_p_absent").first()
            ),
        )
        h_top = h_df.group_by("qid").agg(
            h1_rel=pl.col("release").max() if use_post_slotfill_h1_rel else pl.col("release").first(),
            h1_f0=pl.col("f0").first(),
            h1_fh=pl.col("fh_logp").first(),
            h1_m=pl.col("__m").first(),
            h_max_s2=pl.col("s2").max(),
            h_max_pq=pl.col("__pq").max(),
            h1_pq=pl.col("__pq").first(),
            h1_su=pl.col("__su_rag").first(),
            h1_e2e=pl.col("__e2e").first(),
        )
        q_abs = (
            df.select("qid")
            .unique()
            .join(m_top, on="qid", how="left")
            .join(h_top, on="qid", how="left")
            .with_columns(
                inc_slot1_hyp=(pl.col("h1_rel").fill_null(-1e9) > pl.col("m1_rel").fill_null(-1e9)).cast(pl.Float64),
                inc_rank_adv=(
                    (-pl.col("m1_rel").fill_null(-50.0)).clip(1.0, 500.0).log()
                    - (-pl.col("h1_rel").fill_null(-50.0)).clip(1.0, 500.0).log()
                ).clip(-3.0, 3.0),
                inc_g=(
                    pl.col("m_g_c2").fill_null(0.5)
                    * (
                        (-pl.col("m1_rel").fill_null(-50.0)).clip(1.0, 500.0).log()
                        - (-pl.col("h1_rel").fill_null(-50.0)).clip(1.0, 500.0).log()
                    ).clip(-3.0, 3.0)
                ),
                f0_hm_gap=((pl.col("h1_f0") - pl.col("m1_f0")) / 5.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                fh_hm_gap=((pl.col("h1_fh") - pl.col("m1_fh")) / 5.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                s2_hm_gap=((pl.col("h_max_s2") - pl.col("m_max_s2")) / 3.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                s2_g=(
                    pl.col("m_g_c2").fill_null(0.5)
                    * ((pl.col("h_max_s2") - pl.col("m_max_s2")) / 3.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0)
                ),
                pm_hm_gap=(pl.col("h_max_pq") - pl.col("m_max_pq")).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                pm_pos=(pl.col("h_max_pq") - pl.col("m_max_pq")).clip(0.0, 3.0).fill_null(0.0).fill_nan(0.0),
                pm1_pos=(pl.col("h1_pq") - pl.col("m1_pq")).clip(0.0, 3.0).fill_null(0.0).fill_nan(0.0),
                su1_pos=((pl.col("h1_su") - pl.col("m1_su")) / 2.0).clip(0.0, 3.0).fill_null(0.0).fill_nan(0.0),
                e2e1_pos=((pl.col("h1_e2e") - pl.col("m1_e2e")) / 4.0).clip(0.0, 3.0).fill_null(0.0).fill_nan(0.0),
                top1_phys_pos=(
                    0.5 * (pl.col("h1_pq") - pl.col("m1_pq")) + 0.5 * ((pl.col("h1_su") - pl.col("m1_su")) / 2.0)
                ).clip(0.0, 3.0).fill_null(0.0).fill_nan(0.0),
                # Centered at 0.5 so missing e2e_p_absent is neutral (0.0), never falsely "0% absent"
                e2e_p_absent_c=(pl.col("m1_e2e_abs").clip(0.0, 1.0) - 0.5).fill_null(0.0).fill_nan(0.0),
                s2_m1_margin_z=((pl.col("m1_s2") - pl.col("m2_s2")) / pl.col("m_s2_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
                u_m1_margin_z=((pl.col("m1_um") - pl.col("m2_um")) / pl.col("m_um_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
                pq_m1_margin_z=((pl.col("m1_pq") - pl.col("m2_pq")) / pl.col("m_pq_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
                pq_m1_level=(pl.col("m_max_pq") / 2.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                su_m1_level=(pl.col("m_max_su") / 3.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                sunr_m1_level=(pl.col("m1_sunr") / 2.0).clip(-3.0, 4.0).fill_null(0.0).fill_nan(0.0),
                c1_m1_prob=(
                    pl.when(pl.col("m_max_c1") >= 0.80)
                    .then(pl.col("m_max_c1").clip(0.0, 1.0))
                    .otherwise(0.0)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                ),
                c1_strong=(
                    pl.when(pl.col("m_max_c1") >= 0.80)
                    .then(((pl.col("m_max_c1") - 0.50) * 4.0).clip(0.0, 2.0))
                    .otherwise(0.0)
                    .fill_null(0.0)
                    .fill_nan(0.0)
                ),
                h1_m_level=(pl.col("h1_m") / 3.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
            )
            .sort("qid")
        )

        rank_ch = np.full(n, 1e6, dtype=np.float64)
        gap_ch = np.full(n, -6.0, dtype=np.float64)
        m_idx = m_df["__idx"].to_numpy()
        rank_ch[m_idx] = m_df["rank_ch"].to_numpy()
        gap_ch[m_idx] = m_gap_mono
        h_idx = h_df["__idx"].to_numpy()
        rank_ch[h_idx] = h_df["rank_ch"].to_numpy()
        gap_ch[h_idx] = h_gap_mono

        fnames = list(feature_names)
        q_feat_df = df.select("qid").join(
            q_abs.select("qid", *fnames),
            on="qid",
            how="left",
            maintain_order="left",
        )
        X_pi = np.column_stack([q_feat_df[c].fill_null(0.0).fill_nan(0.0).to_numpy() for c in fnames]).astype(np.float64)

        return {
            "qid": df["qid"].to_numpy(),
            "hyp": df["hyp"].to_numpy(),
            "rank_ch": rank_ch,
            "gap_ch": gap_ch,
            "X_pi": X_pi,
            "q_abs": q_abs,
        }

    def channel_arrays(
        self,
        mod_slots: pl.DataFrame,
        arm1_scores: np.ndarray,
        hyp_m: np.ndarray,
    ) -> ChannelArrays:
        """Extract the same channel inputs for scoring and coefficient replays."""
        assert_no_forbidden_features(mod_slots.columns, context="arm2-score")
        return self._extract_channel_arrays(
            mod_slots,
            arm1_scores,
            hyp_m,
            self.pi_feature_names,
            anchor_col=self.anchor_col,
            use_post_slotfill_h1_rel=self.use_post_slotfill_h1_rel,
            top_k_sd=self.top_k_sd,
            member_gap_col=self.member_gap_col,
            e2e_only_p_absent=self.e2e_only_p_absent,
            first_non_null_p_absent=self.first_non_null_p_absent,
        )

    def score(
        self,
        mod_slots: pl.DataFrame,
        arm1_scores: np.ndarray,
        hyp_m: np.ndarray,
    ) -> tuple[np.ndarray, pl.DataFrame]:
        if mod_slots.is_empty():
            assert_no_forbidden_features(mod_slots.columns, context="arm2-score")
            return (
                np.zeros(0, dtype=np.float64),
                pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64), "pi": pl.Series([], dtype=pl.Float64)}),
            )
        arr = self.channel_arrays(mod_slots, arm1_scores, hyp_m)
        qid = arr["qid"]
        hyp = arr["hyp"]
        log_r = np.log(np.maximum(arr["rank_ch"], 1.0))
        gap = np.where(np.isfinite(arr["gap_ch"]), arr["gap_ch"], -6.0)
        X_pi = arr["X_pi"]

        pi_w = np.asarray(self.pi_weights, dtype=np.float64)
        pi_row = np.clip(_sigmoid(self.pi_bias + X_pi @ pi_w), 1e-6, 1.0 - 1e-6)

        raw_m = self.tau_m * gap - self.gamma_m * log_r
        raw_h = self.tau_h * gap - self.gamma_h * log_r

        rank_ch = arr["rank_ch"]
        order = np.lexsort((rank_ch, hyp.astype(np.int8), qid))
        q_o = qid[order]
        h_o = hyp[order]
        raw_o = np.where(h_o, raw_h[order], raw_m[order])
        raw_o = np.where(np.isfinite(raw_o), raw_o, -1e6)
        log_p_o = np.empty_like(raw_o)
        k_norm = self.channel_norm_k
        n = len(order)
        i = 0
        while i < n:
            j = i + 1
            qi, hi = q_o[i], h_o[i]
            while j < n and q_o[j] == qi and h_o[j] == hi:
                j += 1
            seg = raw_o[i:j]
            head_seg = seg[: min(j - i, k_norm)]
            mx = float(head_seg.max())
            lse = mx + np.log(float(np.exp(head_seg - mx).sum()))
            log_p_o[i:j] = seg - lse
            i = j

        log_p = np.empty_like(log_p_o)
        log_p[order] = log_p_o

        final_log_prob = np.where(hyp, np.log(pi_row) + log_p, np.log(1.0 - pi_row) + log_p)
        q_abs = arr["q_abs"]
        q_x = np.column_stack([q_abs[c].fill_null(0.0).fill_nan(0.0).to_numpy() for c in self.pi_feature_names])
        q_pi = q_abs.select("qid").with_columns(pi=pl.Series(_sigmoid(self.pi_bias + q_x @ pi_w)))
        return final_log_prob, q_pi

    @classmethod
    def fit(
        cls,
        mod_slots: pl.DataFrame,
        arm1_scores: np.ndarray,
        hyp_m: np.ndarray,
        truth_mask: np.ndarray,
        owners: pl.DataFrame,
        *,
        head_per_channel: int = 25,
        l2_pi: float = 0.02,
        c3_absence_damping: float = 1.0,
        anchor_col: str = "s2",
        include_fh_hm_gap: bool = False,
        use_post_slotfill_h1_rel: bool = False,
        pi_feature_names: Sequence[str] | None = None,
        top_k_sd: int | None = None,
        member_gap_col: str = "s",
        e2e_only_p_absent: bool = False,
        first_non_null_p_absent: bool = False,
    ) -> Arm2CrossChannelInterleave:
        assert_no_forbidden_features(mod_slots.columns, context="arm2-fit")
        if pi_feature_names is not None:
            fnames = tuple(pi_feature_names)
        else:
            base_fnames: tuple[str, ...] = (
                "inc_slot1_hyp",
                "inc_rank_adv",
                "f0_hm_gap",
                "e2e_p_absent_c",
                "s2_m1_margin_z",
                "h1_m_level",
            )
            use_fh = bool(include_fh_hm_gap and ("fh_logp" in mod_slots.columns))
            fnames = (*base_fnames, "fh_hm_gap") if use_fh else base_fnames
        arr = cls._extract_channel_arrays(
            mod_slots,
            arm1_scores,
            hyp_m,
            fnames,
            anchor_col=anchor_col,
            use_post_slotfill_h1_rel=use_post_slotfill_h1_rel,
            top_k_sd=top_k_sd,
            member_gap_col=member_gap_col,
            e2e_only_p_absent=e2e_only_p_absent,
            first_non_null_p_absent=first_non_null_p_absent,
        )
        qid = arr["qid"]
        hyp = arr["hyp"]
        rank_ch = arr["rank_ch"]
        gap_ch = arr["gap_ch"]
        X_pi = arr["X_pi"]

        keep = (rank_ch <= head_per_channel) | truth_mask
        idx = np.flatnonzero(keep)
        qid_k = qid[idx]
        hyp_k = hyp[idx]
        log_r_k = np.log(np.maximum(rank_ch[idx], 1.0))
        gap_k = gap_ch[idx]
        X_k = X_pi[idx]
        t_k = truth_mask[idx].astype(bool)

        order = np.argsort(qid_k, kind="stable")
        qid_o = qid_k[order]
        hyp_o = hyp_k[order]
        log_r_o = log_r_k[order]
        gap_o = gap_k[order]
        X_o = X_k[order]
        t_o = t_k[order]

        cls_counts = owners.group_by("cls").len().to_dict(as_series=False)
        cnt_map = dict(zip(cls_counts["cls"], cls_counts["len"], strict=True))
        eff_mix = {"C1": 0.16, "C2": 0.45, "C3": 0.39 * c3_absence_damping}
        q_w_map = {
            int(q): eff_mix.get(c, 0.33) / max(1, cnt_map.get(c, 1)) * owners.height
            for q, c in owners.select("qid", "cls").iter_rows()
        }

        groups = []
        n = len(order)
        i = 0
        while i < n:
            j = i + 1
            qi = qid_o[i]
            while j < n and qid_o[j] == qi:
                j += 1
            h_seg = hyp_o[i:j]
            t_seg = t_o[i:j]
            if h_seg.any() and (~h_seg).any() and t_seg.any():
                w_q = q_w_map.get(int(qi), 0.0)
                if w_q > 0.0:
                    groups.append((i, j, int(np.flatnonzero(t_seg)[0]), w_q))
            i = j

        total_w = sum(g[3] for g in groups)
        # Pre-extract per-query arrays for exact analytic gradient (15x faster than finite diff, identical optimum!)
        q_X = np.stack([X_o[s] for s, _, _, _ in groups], axis=0) if groups else np.zeros((0, len(fnames)), dtype=np.float64)
        q_w = np.asarray([wq for _, _, _, wq in groups], dtype=np.float64) / max(total_w, 1e-12)
        q_is_h = np.asarray([bool(hyp_o[s + tl]) for s, _, tl, _ in groups], dtype=bool)
        m_segs = [
            (gap_o[s:e][~hyp_o[s:e]], log_r_o[s:e][~hyp_o[s:e]], gap_o[s + tl], log_r_o[s + tl], q_w[gi])
            for gi, (s, e, tl, _) in enumerate(groups)
            if not q_is_h[gi]
        ]
        h_segs = [
            (gap_o[s:e][hyp_o[s:e]], log_r_o[s:e][hyp_o[s:e]], gap_o[s + tl], log_r_o[s + tl], q_w[gi])
            for gi, (s, e, tl, _) in enumerate(groups)
            if q_is_h[gi]
        ]

        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            tau_m, gamma_m, tau_h, gamma_h, pi_b = p[:5]
            pi_w = p[5:]
            grad = np.zeros_like(p)
            loss = 0.0
            if len(groups):
                zp = pi_b + q_X @ pi_w
                pi = _sigmoid(zp)
                loss += float(np.sum(q_w * np.where(q_is_h, np.logaddexp(0.0, -zp), np.logaddexp(0.0, zp))))
                d_zp = q_w * (pi - q_is_h.astype(np.float64))
                grad[4] = float(d_zp.sum())
                grad[5:] = q_X.T @ d_zp

            g_tm = 0.0
            g_gm = 0.0
            for gp_m, lr_m, gp_t, lr_t, wq in m_segs:
                rm = tau_m * gp_m - gamma_m * lr_m
                mx = float(rm.max())
                ex = np.exp(rm - mx)
                sm = ex / float(ex.sum())
                lse = mx + float(np.log(ex.sum()))
                loss -= wq * (tau_m * gp_t - gamma_m * lr_t - lse)
                g_tm += wq * (float(np.dot(sm, gp_m)) - gp_t)
                g_gm += wq * (lr_t - float(np.dot(sm, lr_m)))

            g_th = 0.0
            g_gh = 0.0
            for gp_h, lr_h, gp_t, lr_t, wq in h_segs:
                rh = tau_h * gp_h - gamma_h * lr_h
                mx = float(rh.max())
                ex = np.exp(rh - mx)
                sm = ex / float(ex.sum())
                lse = mx + float(np.log(ex.sum()))
                loss -= wq * (tau_h * gp_t - gamma_h * lr_t - lse)
                g_th += wq * (float(np.dot(sm, gp_h)) - gp_t)
                g_gh += wq * (lr_t - float(np.dot(sm, lr_h)))

            grad[0], grad[1], grad[2], grad[3] = g_tm, g_gm, g_th, g_gh
            loss += (
                0.5 * l2_pi * float(np.dot(pi_w, pi_w))
                + 0.5 * l2_pi * float((pi_b + 1.0) ** 2)
                + 0.5 * 0.02 * float(np.dot(p[:4] - 1.2, p[:4] - 1.2))
            )
            grad[:4] += 0.02 * (p[:4] - 1.2)
            grad[4] += l2_pi * (pi_b + 1.0)
            grad[5:] += l2_pi * pi_w
            return float(loss), grad

        _feat_init_bounds: dict[str, tuple[float, tuple[float, float]]] = {
            "inc_slot1_hyp": (1.5, (0.0, 5.0)),
            "inc_rank_adv": (0.6, (0.0, 3.0)),
            "inc_g": (0.5, (0.0, 3.0)),
            "f0_hm_gap": (0.4, (0.0, 2.5)),
            "fh_hm_gap": (0.3, (0.0, 2.5)),
            "s2_hm_gap": (0.5, (0.0, 2.5)),
            "s2_g": (0.5, (0.0, 2.5)),
            "pm_hm_gap": (0.3, (0.0, 2.5)),
            "pm_pos": (0.5, (0.0, 3.0)),
            "pm1_pos": (0.5, (0.0, 3.0)),
            "su1_pos": (0.6, (0.0, 3.0)),
            "e2e1_pos": (0.4, (0.0, 3.0)),
            "top1_phys_pos": (0.6, (0.0, 3.0)),
            "e2e_p_absent_c": (0.5, (0.0, 3.0)),
            "s2_m1_margin_z": (-0.4, (-3.0, 0.0)),
            "u_m1_margin_z": (-0.4, (-3.0, 0.0)),
            "pq_m1_margin_z": (-0.4, (-3.0, 0.0)),
            "pq_m1_level": (-0.3, (-2.5, 0.0)),
            "su_m1_level": (-0.3, (-2.5, 0.0)),
            "sunr_m1_level": (-0.3, (-2.5, 0.0)),
            "c1_m1_prob": (-0.5, (-3.0, 0.0)),
            "c1_strong": (-0.6, (-4.0, 0.0)),
            "h1_m_level": (0.3, (0.0, 2.5)),
        }
        x0_list = [0.4, 1.5, 0.5, 1.3, -1.0]
        bounds: list[tuple[float, float]] = [
            (0.0, 3.0),
            (0.3, 4.0),
            (0.0, 3.0),
            (0.3, 4.0),
            (-3.5, 1.5),
        ]
        for fn in fnames:
            init_v, bnd = _feat_init_bounds[fn]
            x0_list.append(init_v)
            bounds.append(bnd)
        x0 = np.array(x0_list, dtype=np.float64)
        res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
        p = res.x
        return cls(
            tau_m=float(p[0]),
            gamma_m=float(p[1]),
            tau_h=float(p[2]),
            gamma_h=float(p[3]),
            pi_bias=float(p[4]),
            pi_weights=tuple(float(v) for v in p[5:]),
            pi_feature_names=fnames,
            channel_norm_k=head_per_channel,
            anchor_col=anchor_col,
            use_post_slotfill_h1_rel=use_post_slotfill_h1_rel,
            top_k_sd=top_k_sd,
            member_gap_col=member_gap_col,
            e2e_only_p_absent=e2e_only_p_absent,
            first_non_null_p_absent=first_non_null_p_absent,
        )


def save_artifact(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


@dataclass(frozen=True)
class UnifiedBundle:
    """Serialized serving bundle combining PurePhysics, Arm 1, Arm 2, and optional Top-25 Displacement Policy."""

    version: str
    pure_physics: PurePhysicsModel
    arm1_within_formula: Arm1WithinFormulaModel
    arm2_cross_channel: Arm2CrossChannelInterleave
    slot_fill_weights_rel: str
    displacement_policy: object | None = None

    def to_dict(self) -> dict:
        out = {
            "version": self.version,
            "pure_physics": self.pure_physics.to_dict(),
            "arm1_within_formula": self.arm1_within_formula.to_dict(),
            "arm2_cross_channel": self.arm2_cross_channel.to_dict(),
            "slot_fill_weights": self.slot_fill_weights_rel,
        }
        if self.displacement_policy is not None:
            if hasattr(self.displacement_policy, "to_dict"):
                out["displacement_policy"] = self.displacement_policy.to_dict()
            else:
                out["displacement_policy"] = asdict(self.displacement_policy)
        return out


def load_bundle(path: Path) -> UnifiedBundle:
    """Load a saved ``model_bundle.json`` artifact for live serving or replay."""
    raw = json.loads(Path(path).read_text())
    disp_raw = raw.get("displacement_policy")
    disp_cfg = None
    if isinstance(disp_raw, dict):
        from casmi.v8_unify.displacement import Top25DisplacementConfig

        disp_cfg = Top25DisplacementConfig.from_dict(disp_raw)
    return UnifiedBundle(
        version=str(raw["version"]),
        pure_physics=PurePhysicsModel.from_dict(raw["pure_physics"]),
        arm1_within_formula=Arm1WithinFormulaModel.from_dict(raw["arm1_within_formula"]),
        arm2_cross_channel=Arm2CrossChannelInterleave.from_dict(raw["arm2_cross_channel"]),
        slot_fill_weights_rel=str(raw["slot_fill_weights"]),
        displacement_policy=disp_cfg,
    )


def score_bundle(
    slots: pl.DataFrame,
    bundle: UnifiedBundle,
    slotfill_weights: slotfill.Weights,
    *,
    arm: str = "arm2",
) -> tuple[np.ndarray, dict]:
    """Single-call serving entrypoint returning final per-row scores and diagnostics."""
    assert_no_forbidden_features(slots.columns, context="score-bundle")
    if arm == "arm1a":
        _, sc, _, diag = bundle.arm1_within_formula.apply_to_slots(
            slots, slotfill_weights, upgrade_hypotheses=False, member_only_within_formula=True
        )
        return sc, diag
    mod, sc1b, hyp_m, diag = bundle.arm1_within_formula.apply_to_slots(
        slots, slotfill_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    if arm == "arm1b":
        return sc1b, diag
    if arm == "arm2":
        sc2, q_pi = bundle.arm2_cross_channel.score(mod, sc1b, hyp_m)
        return sc2, {**diag, "pi_p50": float(q_pi["pi"].quantile(0.50))}
    raise ValueError(f"unknown arm {arm!r}; expected 'arm1a', 'arm1b', or 'arm2'")


_V11_CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "specuni_rag": ("specuni_rag",),
    "specuni_norag": ("specuni_norag",),
    "specuni_fwd": ("specuni_fwd",),
    "specuni_p_absent": ("specuni_p_absent",),
    "specuni_score": ("specuni_score",),
    "tc_v3_norag": ("tc_v3_norag", "phys_tc_tta_norag", "phys_tcv2_norag"),
    "tc_v3_rag": ("tc_v3_rag", "phys_tc_v3_rag"),
    "tc_v3_bi": ("tc_v3_bi",),
    "fwd5_lce_bilat": ("fwd5_lce_bilat", "phys_fwd5_lce_bilat"),
    "fwd5_stock_bilat": ("fwd5_stock_bilat", "phys_fwd5_stock_bilat"),
    "fwd5_bilat": ("fwd5_bilat", "phys_fwd5_bilat", "phys_fwd40_bilat"),
    "fwd5_ll": ("fwd5_ll", "phys_fwd5_ll", "phys_fwd40_tta_ll"),
    "fwd5_unmatched": ("fwd5_unmatched", "phys_fwd5_unmatched"),
    "fwd5_explained": ("fwd5_explained", "phys_fwd5_explained"),
    "fwd6_lce_bilat": ("fwd6_lce_bilat", "phys_fwd6_lce_bilat"),
    "fwd6_stock_bilat": ("fwd6_stock_bilat", "phys_fwd6_stock_bilat"),
    "fwd6_unmatched": ("fwd6_unmatched", "phys_fwd6_unmatched"),
    "fwd6_explained": ("fwd6_explained", "phys_fwd6_explained"),
    "fwd45_tta_ll": ("fwd45_tta_ll", "phys_fwd45_tta_ll", "phys_fwd45_tta"),
    "fwd45_stock_ll": ("fwd45_stock_ll", "phys_fwd45_stock_ll"),
    "fwd45_ll": ("fwd45_ll", "phys_fwd45_ll", "phys_fwd45_tta_ll", "phys_fwd45_tta"),
    "fwd40_unm_sum": ("fwd40_unm_sum", "phys_fwd40_unm_sum"),
    "e2e_score": ("e2e_score", "phys_e2e_tta"),
    "e2e_v2_score": ("e2e_v2_score", "phys_e2e_v2_tta"),
    "e2e_p_absent": ("e2e_p_absent",),
    "c1_prob": ("c1_prob",),
    "su_basin_std": ("su_basin_std",),
    "iso_delta": ("iso_delta",),
    "iso_gate": ("iso_gate",),
    "iso_score": ("iso_score",),
    "iso_bilat": ("iso_bilat",),
}

_MEAN_AGG_SCORE_COLS: frozenset[str] = frozenset({
    "specuni_p_absent",
    "fwd5_unmatched",
    "fwd5_explained",
    "su_basin_std",
    "iso_delta",
    "iso_gate",
    "iso_score",
    "iso_bilat",
})

_REGIME_FEATURE_REQUIRED_SOURCES: dict[str, tuple[str, ...]] = {
    "has_na": ("q_has_na",),
    "has_neg": ("q_has_neg",),
    "is_dual_pol": ("q_is_dual_pol",),
    "ce_absent": ("q_ce_absent",),
    "is_stepped_ce": ("q_is_stepped_ce",),
    "log_pmz": ("q_pmz",),
    "heavy_pmz": ("q_pmz",),
    "log_n_scans": ("q_n_scans",),
    "log_n_peaks": ("q_n_peaks",),
    "max_c1_prob": ("c1_prob",),
    "c1_strong": ("c1_prob",),
    "su_rag_span": ("specuni_rag",),
    "tc_rag_span": ("tc_v3_rag",),
    "rag_activity": ("specuni_rag", "tc_v3_rag"),
    "fwd5_expl_mean": ("fwd5_explained", "fwd5_unmatched"),
    "fwd5_expl_top10": ("fwd5_explained", "fwd5_unmatched"),
    "fwd5_lce_shift": ("fwd5_lce_bilat",),
    "su_basin_std": ("su_basin_std",),
}

_ENGINE_REQUIRED_SOURCES: dict[str, tuple[str, ...]] = {
    "specuni_eff": ("specuni_rag", "specuni_norag", "specuni_score"),
    "specuni_score": ("specuni_score", "specuni_rag", "specuni_norag"),
    "specuni_norag": ("specuni_norag",),
    "tc_v3_rag_eff": ("tc_v3_rag",),
    "tc_v3_norag": ("tc_v3_norag",),
    "fwd_v11_family": ("fwd5_lce_bilat", "fwd5_bilat", "fwd5_ll", "fwd45_tta_ll", "fwd45_ll"),
    "fwd_v13_family": (
        "fwd5_lce_bilat",
        "fwd5_bilat",
        "fwd5_ll",
        "fwd6_lce_bilat",
        "fwd6_stock_bilat",
        "fwd45_tta_ll",
        "fwd45_ll",
    ),
    "fwd_v13_all4_family": (
        "fwd40_bilat",
        "fwd40_ll",
        "fwd40_tta_ll",
        "fwd5_lce_bilat",
        "fwd6_lce_bilat",
        "fwd45_tta_ll",
        "fwd45_ll",
    ),
    "fwd5_eff": ("fwd5_lce_bilat", "fwd5_bilat", "fwd5_ll"),
    "fwd6_eff": ("fwd6_lce_bilat", "fwd6_stock_bilat", "fwd6_bilat", "fwd6_ll"),
    "fwd45_eff": ("fwd45_tta_ll", "fwd45_ll"),
    "e2e_score": ("e2e_score",),
    "e2e_v2_score": ("e2e_v2_score",),
    "tc_rag": ("tc_rag", "tc_v3_rag"),
    "fwd_family": ("fwd40_bilat", "fwd40_tta_ll", "fwd40_ll", "fwd44_ll", "fwd45_ll", "fwd45_tta_ll"),
}
_ENGINE_REQUIRED_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    # Require BOTH Forward-v5 AND Forward-v4.5 when fwd_v11_family is configured (never silently drop [M+Na]+ Fwd-v4.5!)
    "fwd_v11_family": (("fwd5_lce_bilat", "fwd5_bilat", "fwd5_ll"), ("fwd45_tta_ll", "fwd45_ll")),
    # Require ALL THREE Forward-v5, Forward-v6b, AND Forward-v4.5 when fwd_v13_family is configured!
    "fwd_v13_family": (
        ("fwd5_lce_bilat", "fwd5_bilat", "fwd5_ll"),
        ("fwd6_lce_bilat", "fwd6_stock_bilat", "fwd6_bilat", "fwd6_ll"),
        ("fwd45_tta_ll", "fwd45_ll"),
    ),
}


def _harmonize_v11_slate_scores(slate: pl.DataFrame) -> pl.DataFrame:
    """Coalesce live `serve_v10_native` (`phys_*`) and offline canonical score column names."""
    exprs: list[pl.Expr] = []
    for canon, aliases in _V11_CANONICAL_ALIASES.items():
        present = [a for a in aliases if a in slate.columns]
        if not present:
            continue
        exprs.append(
            pl.coalesce(
                [pl.when(pl.col(a).is_finite()).then(pl.col(a).cast(pl.Float64)).otherwise(None) for a in present]
            ).alias(canon)
        )
    return slate.with_columns(exprs) if exprs else slate


def _fill_missing_formulas_by_smiles(df: pl.DataFrame) -> pl.DataFrame:
    """Populate null/empty `formula` strings using RDKit `CalcMolFormula` once per distinct SMILES."""
    if df.is_empty() or "smiles" not in df.columns:
        return df
    if "formula" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("formula"))
    need_mask = df["formula"].is_null() | (df["formula"].cast(pl.String).str.len_bytes() == 0)
    if not bool(need_mask.any()):
        return df
    uniq_smi = df.filter(need_mask)["smiles"].drop_nulls().unique().to_list()
    if not uniq_smi:
        return df
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    smi_to_f: dict[str, str] = {}
    for smi in uniq_smi:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            smi_to_f[str(smi)] = str(CalcMolFormula(mol))
    if not smi_to_f:
        return df
    return (
        df.with_columns(pl.col("smiles").replace_strict(smi_to_f, default="").alias("__rd_f"))
        .with_columns(
            pl.when(pl.col("formula").is_null() | (pl.col("formula").cast(pl.String).str.len_bytes() == 0))
            .then(pl.when(pl.col("__rd_f").str.len_bytes() > 0).then(pl.col("__rd_f")).otherwise(None))
            .otherwise(pl.col("formula").cast(pl.String))
            .alias("formula")
        )
        .drop("__rd_f")
    )


def _append_rescued_slate_rows(
    work: pl.DataFrame,
    slate: pl.DataFrame,
    join_key: str,
    *,
    return_split: bool = False,
) -> tuple[pl.DataFrame, int] | tuple[pl.DataFrame, int, int]:
    """Append `FormulaHead ±20ppm` DB-rescued rows AND `SpecGen v4` written rows present in `slate` and absent from `work`.

    Returns ``(work_augmented, n_total)`` by default (or ``(work_augmented, n_rescued_db, n_rescued_written)``
    when ``return_split=True``).
    - Non-written rows (`~written`) are DB-rescued members (`member=True, written=False, hyp=False`, `s2=None`).
    - Written rows (`written=True`) are `SpecGen v4` hypotheses (`member=False, written=True, generated=True, hyp=True`)
      with valid RDKit `CalcMolFormula` fallback and Pass-1-safe `release` anchoring.
    """
    if slate.is_empty():
        return (work, 0, 0) if return_split else (work, 0)
    existing = work.select("qid", join_key).unique()
    rescued = slate.join(existing, on=["qid", join_key], how="anti")
    if rescued.is_empty():
        return (work, 0, 0) if return_split else (work, 0)
    rescued = rescued.unique(["qid", join_key], keep="first", maintain_order=True)
    rescued = _fill_missing_formulas_by_smiles(rescued)

    has_written = "written" in rescued.columns
    is_w_expr = pl.col("written").fill_null(False) if has_written else pl.lit(False)
    resc_db = rescued.filter(~is_w_expr)
    resc_wr = rescued.filter(is_w_expr)

    parts: list[pl.DataFrame] = []
    n_db = 0
    n_wr = 0

    if not resc_db.is_empty():
        # Anchor rescued DB members at bottom of each query's Stage-A member release/s for within_formula_reorder_slots,
        # while leaving s2 = NULL so rescued >10ppm DB truths get neutral z_s2 = 0.0 (never crushed at -2..-8 sigma!).
        # Never copy another structure's same-formula f0 (f0 is a per-structure forward log-likelihood!): keep None
        # unless this exact structure already carries its own finite f0 score.
        min_s_expr = (
            pl.col("s").cast(pl.Float64).min().alias("__min_s")
            if "s" in work.columns
            else pl.lit(None, dtype=pl.Float64).alias("__min_s")
        )
        mem_mins = (
            work.filter(pl.col("member") & ~pl.col("written"))
            .group_by("qid")
            .agg(
                __min_rel=pl.col("release").cast(pl.Float64).min() if "release" in work.columns else pl.lit(None, dtype=pl.Float64),
                __min_s=min_s_expr,
            )
        )
        db_f0_expr = (
            pl.when(pl.col("f0").cast(pl.Float64).is_finite())
            .then(pl.col("f0").cast(pl.Float64))
            .otherwise(None)
            if "f0" in resc_db.columns
            else pl.lit(None, dtype=pl.Float64)
        )
        sort_cols_db = [c for c in ("qid", "ik14", "smiles") if c in resc_db.columns]
        db_aug = (
            (resc_db.sort(sort_cols_db, nulls_last=True) if sort_cols_db else resc_db)
            .join(mem_mins, on="qid", how="left", maintain_order="left")
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float64).alias("__r_ord"))
            .with_columns(
                member=pl.lit(True),
                written=pl.lit(False),
                generated=pl.lit(False),
                hyp=pl.lit(False),
                release=pl.col("__min_rel").fill_null(-100.0) - 1.0 - pl.col("__r_ord") * 1e-3,
                s=pl.col("__min_s").fill_null(-10.0) - 1.0,
                s2=pl.lit(None, dtype=pl.Float64),
                q=pl.lit(None, dtype=pl.Float64),
                prior=pl.lit(None, dtype=pl.Float64),
                pmi=pl.lit(None, dtype=pl.Float64),
                sampled=pl.lit(None, dtype=pl.Float64),
                w_rank=pl.lit(None, dtype=pl.Float64),
                f0=db_f0_expr,
                a=pl.lit(None, dtype=pl.Float64),
            )
            .drop("__min_rel", "__min_s", "__r_ord")
        )
        parts.append(db_aug)
        n_db = int(db_aug.height)

    if not resc_wr.is_empty():
        # Anchor SpecGen v4 written hypotheses cleanly below each query's Stage-A min release ordered by w_rank.
        # Keep f0 as None unless this written structure itself was scored by F0 (never fabricate from same-formula max!).
        q_mins = (
            work.group_by("qid").agg(__min_rel=pl.col("release").cast(pl.Float64).min())
            if "release" in work.columns
            else work.select("qid").unique().with_columns(pl.lit(None, dtype=pl.Float64).alias("__min_rel"))
        )
        if "w_rank" in resc_wr.columns:
            resc_wr = resc_wr.sort(["qid", "w_rank"], descending=[False, False], nulls_last=True)
        else:
            resc_wr = resc_wr.sort(["qid"], descending=[False])
        a_expr = (
            pl.col("a").cast(pl.Float64)
            if "a" in resc_wr.columns
            else (
                pl.col("specgen_score").cast(pl.Float64)
                if "specgen_score" in resc_wr.columns
                else pl.lit(None, dtype=pl.Float64)
            )
        )
        wrank_expr = (
            pl.col("w_rank").cast(pl.Float64) if "w_rank" in resc_wr.columns else pl.col("__r_ord")
        )
        wr_f0_expr = (
            pl.when(pl.col("f0").cast(pl.Float64).is_finite())
            .then(pl.col("f0").cast(pl.Float64))
            .otherwise(None)
            if "f0" in resc_wr.columns
            else pl.lit(None, dtype=pl.Float64)
        )
        wr_aug = (
            resc_wr.join(q_mins, on="qid", how="left", maintain_order="left")
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float64).alias("__r_ord"))
            .with_columns(
                member=pl.lit(False),
                written=pl.lit(True),
                generated=pl.lit(True),
                hyp=pl.lit(True),
                pass2_written=pl.lit(True),
                release=pl.col("__min_rel").fill_null(-100.0) - 1.0 - pl.col("__r_ord") * 1e-3,
                s=pl.lit(None, dtype=pl.Float64),
                s2=pl.lit(None, dtype=pl.Float64),
                q=pl.lit(None, dtype=pl.Float64),
                prior=pl.lit(None, dtype=pl.Float64),
                pmi=pl.lit(None, dtype=pl.Float64),
                sampled=pl.lit(None, dtype=pl.Float64),
                w_rank=wrank_expr,
                f0=wr_f0_expr,
                a=a_expr,
            )
            .drop("__min_rel", "__r_ord")
        )
        parts.append(wr_aug)
        n_wr = int(wr_aug.height)

    if not parts:
        return (work, 0, 0) if return_split else (work, 0)

    if n_wr > 0 and "pass2_written" not in work.columns:
        work = work.with_columns(pl.lit(False, dtype=pl.Boolean).alias("pass2_written"))
        parts = [
            p if "pass2_written" in p.columns else p.with_columns(pl.lit(False, dtype=pl.Boolean).alias("pass2_written"))
            for p in parts
        ]

    aligned_parts: list[pl.DataFrame] = []
    for part in parts:
        keep_cols = [c for c in work.columns if c in part.columns]
        missing_exprs = [pl.lit(None, dtype=work.schema[c]).alias(c) for c in work.columns if c not in part.columns]
        cast_exprs = [
            pl.col(c).cast(work.schema[c]) if work.schema[c] != pl.Null else pl.col(c)
            for c in keep_cols
        ]
        aligned_parts.append(part.select(cast_exprs).with_columns(missing_exprs).select(work.columns))
    resc_aligned = pl.concat(aligned_parts, how="vertical_relaxed")

    # Guarantee unique (qid, ik14) across work + resc_aligned for slotfill validate="1:1" joins (never copy metric_key!)
    existing_ik = work.select("qid", "ik14").unique().with_columns(pl.lit(True).alias("__dup_ik"))
    resc_aligned = (
        resc_aligned.join(existing_ik, on=["qid", "ik14"], how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("__dup_ik").fill_null(False) | pl.col("ik14").is_null() | (pl.col("ik14") == ""))
            .then(pl.format("__resc_{}", pl.int_range(pl.len())))
            .otherwise(pl.col("ik14").cast(pl.String))
            .alias("ik14")
        )
        .drop("__dup_ik")
    )
    if resc_aligned.select("qid", "ik14").is_duplicated().any():
        resc_aligned = resc_aligned.with_columns(
            pl.when(pl.int_range(pl.len()).over(["qid", "ik14"]) > 0)
            .then(pl.format("__resc_{}", pl.int_range(pl.len())))
            .otherwise(pl.col("ik14"))
            .alias("ik14")
        )
    out_df = pl.concat([work, resc_aligned], how="vertical_relaxed")
    return (out_df, n_db, n_wr) if return_split else (out_df, n_db + n_wr)


def validate_required_physics_engines(
    work: pl.DataFrame,
    pure_physics: PurePhysicsModel | None,
    *,
    available_cols: Sequence[str] | None = None,
    context: str = "v11-unify-serve",
) -> None:
    """Fail loudly if any configured PurePhysicsModel engine (or required sub-engine) is missing or all-null."""
    if pure_physics is None:
        return
    missing_engs: list[str] = []
    reg_active = pure_physics.has_regime_gating()
    for eng_col, w in zip(pure_physics.engine_cols, pure_physics.weights, strict=True):
        if not reg_active and w <= 0.0:
            continue
        req_groups = _ENGINE_REQUIRED_GROUPS.get(eng_col)
        if req_groups is not None:
            for grp_srcs in req_groups:
                has_fin = any(
                    (s in work.columns and int(work[s].is_finite().fill_null(False).sum()) > 0)
                    for s in grp_srcs
                )
                if not has_fin:
                    missing_engs.append(f"{eng_col} (missing finite sub-engine in {grp_srcs})")
        else:
            srcs = _ENGINE_REQUIRED_SOURCES.get(eng_col, (eng_col,))
            has_fin = any(
                (s in work.columns and int(work[s].is_finite().fill_null(False).sum()) > 0)
                for s in srcs
            )
            if not has_fin:
                missing_engs.append(f"{eng_col} (expected any finite in {srcs})")
    if reg_active:
        for r_feat in pure_physics.regime_feature_names:
            r_srcs = _REGIME_FEATURE_REQUIRED_SOURCES.get(r_feat)
            if r_srcs is None:
                continue
            has_fin = any(
                (s in work.columns and int(work[s].is_finite().fill_null(False).sum()) > 0)
                for s in r_srcs
            )
            if not has_fin:
                missing_engs.append(f"regime:{r_feat} (expected any finite in {r_srcs})")
    if missing_engs:
        avail = sorted(available_cols if available_cols is not None else work.columns)
        raise ValueError(
            f"{context} missing required configured physics engine(s): {missing_engs}. "
            f"Available slate columns: {avail}"
        )


def prepare_slot_fill_with_scored_slate(
    full_slots: pl.DataFrame,
    scored_slate: pl.DataFrame,
    *,
    pure_physics: PurePhysicsModel | None = None,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
    strict_required_engines: bool = True,
    context: str = "v11-unify-serve",
) -> tuple[pl.DataFrame, dict[str, str], str, int, int]:
    """Harmonize live `phys_*` scores, resolve canonical `(qid, metric_key)`, preserve genuine `s2=NULL` rescues,
    attach FormulaHead + physics scores onto `full_slots`, and validate required engines.

    Shared by BOTH `score_v11_unify_on_slot_fill` and `v12-CommonKey` (`score_common_key_on_slot_fill`).
    Returns ``(work, km, join_key, n_rescued_db, n_written_added)``.
    """
    from casmi.v8_unify.replay import resolve_metric_keys

    assert_no_forbidden_features(full_slots.columns, context=f"{context}-slots")
    assert_no_forbidden_features(scored_slate.columns, context=f"{context}-slate")

    if full_slots.is_empty():
        # Empty-DB / all-written SpecGen v4 fallback: materialize empty Stage-A schema so scored_slate rows flow cleanly.
        work = pl.DataFrame(
            {
                "qid": pl.Series([], dtype=pl.Int64),
                "ik14": pl.Series([], dtype=pl.String),
                "smiles": pl.Series([], dtype=pl.String),
                "formula": pl.Series([], dtype=pl.String),
                "member": pl.Series([], dtype=pl.Boolean),
                "written": pl.Series([], dtype=pl.Boolean),
                "generated": pl.Series([], dtype=pl.Boolean),
                "hyp": pl.Series([], dtype=pl.Boolean),
                "release": pl.Series([], dtype=pl.Float64),
                "s": pl.Series([], dtype=pl.Float64),
                "s2": pl.Series([], dtype=pl.Float64),
                "a": pl.Series([], dtype=pl.Float64),
                "q": pl.Series([], dtype=pl.Float64),
                "prior": pl.Series([], dtype=pl.Float64),
                "pmi": pl.Series([], dtype=pl.Float64),
                "f0": pl.Series([], dtype=pl.Float64),
                "sampled": pl.Series([], dtype=pl.Float64),
                "w_rank": pl.Series([], dtype=pl.Float64),
            }
        )
    else:
        work = full_slots.with_columns(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String) if "ik14" in full_slots.columns else pl.lit("", dtype=pl.String).alias("ik14"),
        )
        raw_fill: list[pl.Expr] = []
        if "release" not in work.columns:
            raw_fill.append(pl.lit(0.0, dtype=pl.Float64).alias("release"))
        for col in ("s", "q", "prior", "sampled", "w_rank", "f0", "a"):
            if col not in work.columns:
                raw_fill.append(pl.lit(None, dtype=pl.Float64).alias(col))
        if "written" not in work.columns:
            raw_fill.append(pl.lit(False, dtype=pl.Boolean).alias("written"))
        if "member" not in work.columns:
            w_e = pl.col("written").fill_null(False) if "written" in work.columns else pl.lit(False)
            raw_fill.append((~w_e).alias("member"))
        if "generated" not in work.columns:
            raw_fill.append(pl.lit(False, dtype=pl.Boolean).alias("generated"))
        if raw_fill:
            work = work.with_columns(raw_fill)
    if "pmi" not in work.columns and "q" in work.columns and "prior" in work.columns:
        work = work.with_columns((pl.col("q") - pl.col("prior")).alias("pmi"))
    if "hyp" not in work.columns and "member" in work.columns and "written" in work.columns:
        work = work.with_columns((~pl.col("member").fill_null(False) | pl.col("written").fill_null(False)).alias("hyp"))

    slate = _harmonize_v11_slate_scores(
        scored_slate.with_columns(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String) if "ik14" in scored_slate.columns else pl.lit("", dtype=pl.String).alias("ik14"),
        )
    )

    # Strip any "~<hash>" certified-singleton surrogate keys from key_map so exact 14-char metric_keys
    # are ALWAYS used whenever two distinct SMILES on the same query can collide (same composition, rings,
    # and heavy_skeleton). Guaranteed non-colliding singletons across `work ∪ slate` receive a deterministic
    # `"~" + blake2b_64(smiles)` key: identical SMILES in `work` and `slate` join 1:1, colliding tautomers /
    # stereoisomers get their exact 14-char metric_key, and TautomerEnumerator skips ~93% of non-colliding rows!
    km: dict[str, str] = {
        str(s): str(k)
        for s, k in (key_map or {}).items()
        if isinstance(k, str) and k and not k.startswith("~")
    }
    can_use_mk = "smiles" in work.columns and ("metric_key" in slate.columns or "smiles" in slate.columns)
    if can_use_mk:
        import hashlib

        from casmi import compile_cache
        from casmi.structure.composition import composition_rings
        from casmi.structure.digests import skeletons

        slate_qids = sorted(int(q) for q in slate["qid"].unique().to_list()) if not slate.is_empty() else []
        use_skeleton_gate = "smiles" in slate.columns
        surr_map: dict[str, str] = {}
        if use_skeleton_gate:
            union_parts: list[pl.DataFrame] = []
            if not slate.is_empty():
                union_parts.append(slate.select(pl.col("qid").cast(pl.Int64), pl.col("smiles").cast(pl.String)))
            if slate_qids:
                work_on_slate_q = work.filter(pl.col("qid").is_in(slate_qids))
                if not work_on_slate_q.is_empty():
                    union_parts.append(
                        work_on_slate_q.select(pl.col("qid").cast(pl.Int64), pl.col("smiles").cast(pl.String))
                    )
            if "metric_key" in work.columns:
                tilde_w = work.filter(pl.col("metric_key").cast(pl.String).str.starts_with("~"))
                if not tilde_w.is_empty():
                    # Include all sibling rows on any non-slate qid that has a "~" row so tautomers
                    # of already-resolved siblings are never mistaken for singletons.
                    tilde_qids = tilde_w["qid"].unique().implode()
                    union_parts.append(
                        work.filter(pl.col("qid").is_in(tilde_qids)).select(
                            pl.col("qid").cast(pl.Int64), pl.col("smiles").cast(pl.String)
                        )
                    )
            if union_parts:
                q_sm = (
                    pl.concat(union_parts, how="vertical")
                    .filter(pl.col("smiles").is_not_null() & (pl.col("smiles").str.len_bytes() > 0))
                    .unique(["qid", "smiles"])
                )
                if not q_sm.is_empty():
                    uniq_sm = q_sm["smiles"].unique()
                    comp_u, rings_u = composition_rings(uniq_sm)
                    cr_df = pl.DataFrame({"smiles": uniq_sm, "_c": comp_u, "_r": rings_u})
                    tagged = q_sm.join(cr_df, on="smiles", how="left")
                    loose = pl.col("_c").is_null() | (pl.col("_c") == 0)
                    n_loose = loose.sum().over("qid")
                    by_c = pl.len().over("qid", "_c")
                    unk_r = (pl.col("_r") < 0).sum().over("qid", "_c")
                    partner = pl.when(loose).then(pl.len().over("qid") > 1).otherwise(
                        (n_loose > 0)
                        | pl.when(pl.col("_r") < 0).then(by_c > 1)
                        .otherwise(pl.len().over("qid", "_c", "_r") + unk_r > 1)
                    )
                    near_df = tagged.filter(partner)
                    need_exact_set: set[str] = set()
                    # Always resolve any unknown-composition (`_c == 0`) smiles directly
                    loose_sm = cr_df.filter(pl.col("_c").is_null() | (pl.col("_c") == 0))["smiles"].to_list()
                    need_exact_set.update(s for s in loose_sm if s not in km)
                    if not near_df.is_empty():
                        near_smiles = near_df["smiles"].unique().to_list()
                        sk_workers = 1 if len(near_smiles) < 1500 else compile_cache.pool_size(workers)
                        sk_arr = skeletons(near_smiles, workers=sk_workers)
                        sk_df = pl.DataFrame({"smiles": near_smiles, "_sk": pl.Series(sk_arr, dtype=pl.UInt64)})
                        near_sk = near_df.join(sk_df, on="smiles", how="left")
                        coll_sm = (
                            near_sk.filter((pl.col("_sk") == 0) | (pl.len().over("qid", "_sk") > 1))["smiles"]
                            .unique()
                            .to_list()
                        )
                        need_exact_set.update(s for s in coll_sm if s not in km)
                    if need_exact_set:
                        km = resolve_metric_keys(sorted(need_exact_set), km, workers=workers)
                    for s in uniq_sm.to_list():
                        if s not in km:
                            surr_map[s] = "~" + hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()
        else:
            # When slate lacks `smiles` and only has exact 14-char `metric_key`s, resolve exact keys directly.
            need_sm: set[str] = set()
            if slate_qids:
                work_on_slate_q = work.filter(pl.col("qid").is_in(slate_qids))
                need_sm.update(s for s in work_on_slate_q["smiles"].drop_nulls().unique().to_list() if s not in km)
            if "metric_key" in work.columns:
                tilde_w = work.filter(pl.col("metric_key").cast(pl.String).str.starts_with("~"))
                if not tilde_w.is_empty():
                    need_sm.update(s for s in tilde_w["smiles"].drop_nulls().unique().to_list() if s not in km)
            if need_sm:
                km = resolve_metric_keys(sorted(need_sm), km, workers=workers)

        full_km = {**surr_map, **km} if surr_map else km
        if "metric_key" not in work.columns:
            work = (
                work.with_columns(pl.col("smiles").replace_strict(full_km, default="").alias("__mk_res"))
                .with_columns(
                    pl.when(pl.col("__mk_res").str.len_bytes() > 0)
                    .then(pl.col("__mk_res"))
                    .otherwise(pl.col("ik14"))
                    .alias("metric_key")
                )
                .drop("__mk_res")
            )
        else:
            cur_mk = pl.col("metric_key").cast(pl.String)
            work = (
                work.with_columns(pl.col("smiles").replace_strict(full_km, default="").alias("__mk_res"))
                .with_columns(
                    pl.when(
                        (pl.col("__mk_res").str.len_bytes() > 0)
                        & (
                            (~pl.col("__mk_res").str.starts_with("~"))
                            | cur_mk.is_null()
                            | (cur_mk.str.len_bytes() == 0)
                            | cur_mk.str.starts_with("~")
                        )
                    )
                    .then(pl.col("__mk_res"))
                    .otherwise(cur_mk)
                    .alias("metric_key")
                )
                .drop("__mk_res")
            )
        if "smiles" in slate.columns:
            slate = (
                slate.with_columns(pl.col("smiles").replace_strict(full_km, default="").alias("__mk_res"))
                .with_columns(
                    pl.when(pl.col("__mk_res").str.len_bytes() > 0)
                    .then(pl.col("__mk_res"))
                    .otherwise(
                        pl.col("metric_key").cast(pl.String)
                        if "metric_key" in slate.columns
                        else pl.col("ik14").cast(pl.String)
                    )
                    .alias("metric_key")
                )
                .drop("__mk_res")
            )
        join_key = "metric_key"
    else:
        join_key = "ik14"

    # Preserve FormulaHead ±20ppm live DB-rescued rows AND SpecGen v4 written hypotheses present in scored_slate
    work, n_rescued, n_written_added = _append_rescued_slate_rows(work, slate, join_key, return_split=True)

    # Sanitize ALL nonfinite incoming f0 values (+inf, -inf, NaN) -> null before f0_rank / f0_gap computation
    if "f0" in work.columns:
        work = work.with_columns(
            pl.when(pl.col("f0").cast(pl.Float64).is_finite())
            .then(pl.col("f0").cast(pl.Float64))
            .otherwise(None)
            .alias("f0")
        )

    # Attach FormulaHead ±20ppm by (qid, formula) across the ENTIRE slot_fill table (members + edits + writes)
    if "fh_logp" in slate.columns and "formula" in slate.columns and "formula" in work.columns:
        fh_cols = [c for c in ("fh_logp", "fh_prob", "fh_rank") if c in slate.columns]
        fh_tbl = (
            slate.filter(pl.col("fh_logp").is_finite())
            .select("qid", "formula", *[pl.col(c).cast(pl.Float64) for c in fh_cols])
            .group_by(["qid", "formula"])
            .agg([pl.col(c).first() for c in fh_cols])
        )
        drop_fh = [c for c in fh_cols if c in work.columns]
        if drop_fh:
            work = work.drop(drop_fh)
        work = work.join(fh_tbl, on=["qid", "formula"], how="left", maintain_order="left")

    # Join query-level acquisition features strictly on `qid` (never drop onto NULL non-slate rows!)
    present_acq = [c for c in REGIME_ACQ_COLS if c in slate.columns]
    if present_acq:
        acq_tbl = (
            slate.select(
                pl.col("qid").cast(pl.Int64),
                *[
                    pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None).alias(c)
                    for c in present_acq
                ],
            )
            .group_by("qid")
            .agg([pl.col(c).mean() for c in present_acq])
        )
        drop_acq = [c for c in present_acq if c in work.columns]
        if drop_acq:
            work = work.drop(drop_acq)
        work = work.join(acq_tbl, on="qid", how="left", maintain_order="left")

    # Join harmonized canonical physics columns by (qid, metric_key) [or (qid, ik14) fallback]
    canon_score_cols = tuple(_V11_CANONICAL_ALIASES.keys())
    present_scores = [c for c in canon_score_cols if c in slate.columns]
    if present_scores:
        sc_tbl = (
            slate.select("qid", join_key, *[pl.col(c).cast(pl.Float64) for c in present_scores])
            .group_by(["qid", join_key])
            .agg([pl.col(c).mean() if c in _MEAN_AGG_SCORE_COLS else pl.col(c).max() for c in present_scores])
        )
        drop_sc = [
            c for c in present_scores
            if c in work.columns and c not in ("iso_delta", "iso_gate", "iso_score", "iso_bilat")
        ]
        if drop_sc:
            work = work.drop(drop_sc)
        iso_overlap = [c for c in ("iso_delta", "iso_gate", "iso_score", "iso_bilat") if c in present_scores and c in work.columns]
        if iso_overlap:
            sc_tbl_ren = sc_tbl.rename({c: f"__sl_{c}" for c in iso_overlap})
            work = work.join(sc_tbl_ren, on=["qid", join_key], how="left", validate="m:1", maintain_order="left").with_columns(
                [pl.coalesce([pl.col(f"__sl_{c}"), pl.col(c).cast(pl.Float64)]).alias(c) for c in iso_overlap]
            ).drop([f"__sl_{c}" for c in iso_overlap])
        else:
            work = work.join(sc_tbl, on=["qid", join_key], how="left", validate="m:1", maintain_order="left")

    # Fail loudly if any configured PurePhysicsModel engine (or required sub-engine / regime feature) is missing
    if strict_required_engines:
        validate_required_physics_engines(work, pure_physics, available_cols=slate.columns, context=context)

    return work, km, join_key, n_rescued, n_written_added


def score_v11_unify_on_slot_fill(
    full_slots: pl.DataFrame,
    scored_slate: pl.DataFrame,
    bundle: UnifiedBundle,
    slotfill_weights: slotfill.Weights,
    *,
    key_map: dict[str, str] | None = None,
    k: int = 25,
    workers: int = 4,
    use_e2e_p_absent: bool | None = None,
    strict_required_engines: bool = True,
) -> tuple[pl.DataFrame, np.ndarray, dict]:
    """Production serving entrypoint for `v11-Unify`: merges scored `v11` physics onto FULL `slot_fill`.

    Preserves 100% of Stage-A `slot_fill` (`member` + `edit` + `written`, zero `k_edit=8, k_written=8`
    truncation), preserves `FormulaHead ±20ppm` live DB-rescued rows, harmonizes `phys_*` and offline
    canonical engine columns with loud missing-engine checks, joins by `(qid, metric_key)` (zero
    stereoisomer `ik14` collision), runs exact `Arm1 + Arm2CrossChannelInterleave`, and verifies
    `dup_metric_key_qids == 0` on emitted top-`k` SMILES.
    """
    from casmi.v8_unify.replay import issue_top25_from_scores

    assert_no_forbidden_features(full_slots.columns, context="v11-unify-serve-slots")
    assert_no_forbidden_features(scored_slate.columns, context="v11-unify-serve-slate")

    if full_slots.is_empty() and scored_slate.is_empty():
        empty_top = pl.DataFrame(
            {"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))}
        )
        return (
            empty_top,
            np.zeros(0, dtype=np.float64),
            {
                "bundle_version": bundle.version,
                "slots_rows": 0,
                "rescued_rows_included": 0,
                "written_rows_included": 0,
                "pi_p50": 0.0,
                "pi_p10": 0.0,
                "pi_p90": 0.0,
                "dup_metric_key_qids": 0,
                "nan_count": 0,
            },
        )

    work, km, join_key, n_rescued, n_written_added = prepare_slot_fill_with_scored_slate(
        full_slots,
        scored_slate,
        pure_physics=bundle.pure_physics,
        key_map=key_map,
        workers=workers,
        strict_required_engines=strict_required_engines,
        context="v11-unify-serve",
    )

    # Auto-detect whether bundle uses e2e_p_absent
    if use_e2e_p_absent is None:
        use_e2e_p_absent = "e2e_p_absent_c" in bundle.arm2_cross_channel.pi_feature_names
    mod, sc1b, hyp_m, diag = bundle.arm1_within_formula.apply_to_slots(
        work, slotfill_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    mod_a2 = mod if use_e2e_p_absent else (mod.drop("e2e_p_absent") if "e2e_p_absent" in mod.columns else mod)
    sc2, q_pi = bundle.arm2_cross_channel.score(mod_a2, sc1b, hyp_m)
    if not np.isfinite(sc2).all():
        n_bad = int((~np.isfinite(sc2)).sum())
        raise RuntimeError(f"v11-Unify decision layer emitted {n_bad} non-finite scores")
    top25, km = issue_top25_from_scores(work, sc2, key_map=km, k=k, workers=workers)

    # Hard invariant: zero duplicate metric_keys within any emitted query's top-k list
    # Also compute aggregate hyp@1 / hyp@5 / hyp@25 channel share (strictly aggregate-only)
    hyp_mk_by_q: dict[int, set[str]] = {}
    if "hyp" in work.columns and join_key in work.columns:
        for q_val, hk in (
            work.filter(pl.col("hyp").fill_null(False))
            .select(pl.col("qid").cast(pl.Int64), pl.col(join_key).cast(pl.String))
            .iter_rows()
        ):
            if hk:
                hyp_mk_by_q.setdefault(int(q_val), set()).add(hk)

    dup_qids = 0
    n_q_top = 0
    n_q_with_hyps = 0
    h1_cnt = 0
    h5_cnt = 0
    h25_cnt = 0
    for q_val, sm_list in top25.select("qid", "smiles").iter_rows():
        n_q_top += 1
        mkeys = [km.get(s, "") for s in sm_list if s]
        if len(set(mkeys)) != len(mkeys):
            dup_qids += 1
        hset = hyp_mk_by_q.get(int(q_val))
        if hset:
            n_q_with_hyps += 1
            if mkeys and mkeys[0] in hset:
                h1_cnt += 1
            if any(m in hset for m in mkeys[:5]):
                h5_cnt += 1
            if any(m in hset for m in mkeys[:25]):
                h25_cnt += 1
    if dup_qids > 0:
        raise RuntimeError(f"v11-Unify emitted duplicate metric_keys on {dup_qids} queries")

    pi_vals = q_pi["pi"].to_numpy() if not q_pi.is_empty() else np.array([0.0], dtype=np.float64)
    denom_h = max(1, n_q_with_hyps)
    denom_all = max(1, n_q_top)
    n_hyp_rows = int(work["hyp"].fill_null(False).sum()) if "hyp" in work.columns else 0
    n_written_rows = int(work["written"].fill_null(False).sum()) if "written" in work.columns else 0
    full_diag = {
        **diag,
        "bundle_version": bundle.version,
        "slots_rows": int(work.height),
        "hyp_rows": n_hyp_rows,
        "written_rows": n_written_rows,
        "rescued_rows_included": int(n_rescued),
        "written_rows_included": int(n_written_added),
        "join_key": join_key,
        "pi_p50": float(np.quantile(pi_vals, 0.50)),
        "pi_p10": float(np.quantile(pi_vals, 0.10)),
        "pi_p90": float(np.quantile(pi_vals, 0.90)),
        "queries_total": int(n_q_top),
        "queries_with_hyps": int(n_q_with_hyps),
        "hyp_at_1": round(h1_cnt / denom_h, 5) if n_q_with_hyps > 0 else 0.0,
        "hyp_at_5": round(h5_cnt / denom_h, 5) if n_q_with_hyps > 0 else 0.0,
        "hyp_at_25": round(h25_cnt / denom_h, 5) if n_q_with_hyps > 0 else 0.0,
        "hyp_at_1_all": round(h1_cnt / denom_all, 5) if n_q_top > 0 else 0.0,
        "hyp_at_5_all": round(h5_cnt / denom_all, 5) if n_q_top > 0 else 0.0,
        "hyp_at_25_all": round(h25_cnt / denom_all, 5) if n_q_top > 0 else 0.0,
        "dup_metric_key_qids": 0,
        "nan_count": 0,
    }
    return top25, sc2, full_diag
