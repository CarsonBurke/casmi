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
    r = pl.when(pl.col(col).is_finite() & pl.col(ref_col).is_finite()).then(
        pl.col(ref_col).cast(pl.Float64)
    ).otherwise(None)
    z_x = (x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)
    z_r = (r - r.mean().over(grp)) / r.std().over(grp).fill_null(0.0).replace(0.0, 1.0)
    resid = (z_x - z_r).clip(-clip_val, clip_val).fill_null(0.0).fill_nan(0.0)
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
    ref_expr = (
        pl.coalesce(
            pl.when(pl.col(ref_col).is_finite()).then(pl.col(ref_col).cast(pl.Float64)).otherwise(None),
            pl.when(pl.col("s2").is_finite()).then(pl.col("s2").cast(pl.Float64)).otherwise(None),
        )
        if ref_col != "s2" and ref_col in listed.columns
        else pl.col("s2").cast(pl.Float64).fill_nan(None)
    )
    top20 = (
        listed.select("qid", ref_expr.alias("__ref"), "q", "pmi")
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


@dataclass(frozen=True)
class PurePhysicsModel:
    """Strictly monotone consensus over spectrum-only physics engines (E2E, TreeCross, Forward+bilat).

    Combines standardized z-scores with bounded rank percentiles (``pct_mix``) and explicit
    absent-predicted-peak disproof (``-fwd40_unm_sum``) when available, returning NaN on rows
    where none of the physics engines are finite.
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PurePhysicsModel:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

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
        num = np.zeros(work.height, dtype=np.float64)
        den = np.zeros(work.height, dtype=np.float64)
        for col, w in zip(self.engine_cols, self.weights, strict=True):
            if col not in work.columns or w <= 0.0:
                continue
            fin = work.select(pl.col(col).is_finite().fill_null(False)).to_series().to_numpy()
            z = z_within_group(work, col, group=group, clip_val=4.5)
            if self.pct_mix > 0.0:
                p = 1.73205 * pct_within_group(work, col, group=group)
                val = (1.0 - self.pct_mix) * z + self.pct_mix * p
            else:
                val = z
            num += np.where(fin, w * val, 0.0)
            den += np.where(fin, w, 0.0)
        if self.w_neg_unm > 0.0 and "fwd40_unm_sum" in work.columns:
            fin = work.select(pl.col("fwd40_unm_sum").is_finite().fill_null(False)).to_series().to_numpy()
            neg = work.with_columns((-pl.col("fwd40_unm_sum")).alias("__neg_unm"))
            z_u = z_within_group(neg, "__neg_unm", group=group, clip_val=4.5)
            num += np.where(fin, self.w_neg_unm * z_u, 0.0)
            den += np.where(fin, self.w_neg_unm, 0.0)
        base = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)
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

        Z = np.column_stack([
            (1.0 - pct_mix) * z_within_group(work_f, c, group=group, clip_val=4.5)
            + pct_mix * 1.73205 * pct_within_group(work_f, c, group=group)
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

        # Principled family-balanced prior: Forward family (v4.0+bilat, v4.4, v4.5; perm=0.0956) carries 0.50,
        # E2E v10.2 (perm=0.0994) carries 0.34, TreeCross-v7b (perm=0.1066) carries 0.16, SpecUni carries 0.40.
        prior_map = {"e2e_score": 0.34, "tc_rag": 0.16, "fwd_family": 0.50, "specuni_score": 0.40, "s1u_v5": 0.25}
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
    gate_weights: tuple[float, float, float, float]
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Arm1WithinFormulaModel:
        d2 = dict(d)
        if isinstance(d2["physics_model"], dict):
            d2["physics_model"] = PurePhysicsModel.from_dict(d2["physics_model"])
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d2.items()})

    def _design_listed(self, listed: pl.DataFrame) -> dict[str, np.ndarray]:
        p_phys = self.physics_model.score(listed, group=("qid", "formula"))
        work = listed.with_columns(pl.Series("__p_phys", p_phys))
        base_col = self.base_anchor_col if (self.base_anchor_col in work.columns) else "s2"
        use_su_anchor = self.specuni_anchor and ("specuni_score" in work.columns)
        if use_su_anchor:
            # Pure SpecUni anchor on scored rows with exact 0.000-sigma tail fallback to base_col
            expr_a = _centered_z_upgrade_expr(work, base_col, "specuni_score", ["qid", "formula"], 1.0, clip_val=6.0)
            assert expr_a is not None
            z_s2 = work.select(expr_a.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()
            anchor_col = "specuni_score"
        else:
            z_s2 = z_within_group(work, base_col, clip_val=6.0)
            anchor_col = base_col
        # Top-1-only normalized margin: positive ONLY on the anchor leader of each formula
        # (protects clear C1/easy-C2 heads WITHOUT double-counting z_s2 across the rest of the list!).
        s2_clean = pl.col(anchor_col).cast(pl.Float64).fill_nan(None)
        s2_sd = (
            work.select(s2_clean.std().over("qid", "formula").fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0))
            .to_series()
            .to_numpy()
        )
        top2 = (
            work.select("qid", "formula", s2_clean.alias("s2"))
            .sort(["qid", "formula", "s2"], descending=[False, False, True], nulls_last=True)
            .group_by(["qid", "formula"])
            .agg(
                __s2_first=pl.col("s2").first(),
                __s2_second=pl.col("s2").slice(1, 1).first(),
            )
        )
        t2 = work.select("qid", "formula", s2_clean.alias("s2")).join(top2, on=["qid", "formula"], how="left", maintain_order="left")
        lead = (t2["s2"] - t2["__s2_second"]).clip(0.0, None).fill_null(0.0).fill_nan(0.0).to_numpy()
        is_first = (t2["s2"] >= t2["__s2_first"] - 1e-12).fill_null(False).to_numpy()
        s2_gap_z = np.where(is_first, np.clip(lead / np.maximum(s2_sd, 1e-6), 0.0, 4.0), 0.0)
        grp_margin = (t2["__s2_first"] - t2["__s2_second"]).clip(0.0, None).fill_null(0.0).fill_nan(0.0).to_numpy()
        s2_grp_margin_z = np.clip(grp_margin / np.maximum(s2_sd, 1e-6), 0.0, 4.0)
        z_q = z_within_group(work, "q", clip_val=5.0)
        z_pmi = z_within_group(work, "pmi", clip_val=5.0)
        R_c2 = query_c2_reliability_features(work, ref_col=anchor_col)
        resid_phys = (
            np.zeros(work.height, dtype=np.float64)
            if use_su_anchor
            else centered_residual_within_group(work, "__p_phys", ref_col=base_col, clip_val=4.0)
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
            "resid_specuni": resid_specuni,
            "resid_w5": resid_w5,
            "P_extra": P_extra,
        }

    def score_listed(self, listed: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(u_listed, w_c2_per_row, p_phys_per_row)``."""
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
        if len(self.extra_plugin_weights):
            u = u + d["P_extra"] @ np.asarray(self.extra_plugin_weights, dtype=np.float64)
        return u, w_c2, d["p_phys"]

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
        listed_mask = (~slots["written"]).to_numpy()
        listed = slots.filter(~pl.col("written"))
        u_listed, w_c2_listed, _ = self.score_listed(listed)
        # Cross-formula query-level physics score for hypothesis ranking (valid across formulas inside qid)
        p_phys_q_listed = self.physics_model.score(listed, group=("qid",))

        full_within = np.zeros(slots.height, dtype=np.float64)
        full_within[listed_mask] = u_listed
        full_p_phys_q = np.full(slots.height, np.nan, dtype=np.float64)
        full_p_phys_q[listed_mask] = p_phys_q_listed

        mod = within_formula_reorder_slots(
            slots,
            full_within,
            rank_cols=("release", "s"),
            member_only=member_only_within_formula,
        ).with_columns(pl.Series("__p_phys_q", full_p_phys_q))

        feat = slotfill.features(mod)
        m_base = slotfill.score(feat, slotfill_weights)
        hyp = feat["hyp"].to_numpy()
        if upgrade_hypotheses:
            m = m_base.copy()
            f0_gap = feat["f0_gap"].fill_null(0.0).fill_nan(0.0).to_numpy()
            f0_rank = feat["f0_rank"].fill_null(0.0).fill_nan(0.0).to_numpy()
            m = m + self.hyp_f0_extra * f0_gap + self.hyp_f0_rank_extra * f0_rank
            if (self.hyp_phys_weight != 0.0 or self.hyp_specuni_weight != 0.0) and hyp.any():
                # Compute strictly on hypothesis rows using query-level physics (exact train/serve parity!)
                hf = feat.filter(pl.Series(hyp))
                is_lh = (~hf["written"]).to_numpy()
                h_ref = self.base_anchor_col if (self.base_anchor_col in hf.columns) else "s2"
                if self.hyp_phys_weight != 0.0:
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
        aligned = slots.select("qid", "ik14").join(
            feat.select("qid", "ik14", "__slot_fill", "__m"),
            on=["qid", "ik14"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        diag = {
            "w_c2_p10": float(np.quantile(w_c2_listed, 0.10)),
            "w_c2_p50": float(np.quantile(w_c2_listed, 0.50)),
            "w_c2_p90": float(np.quantile(w_c2_listed, 0.90)),
            "w_c2_mean": float(np.mean(w_c2_listed)),
        }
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
        use_class_weights: bool = True,
        fit_hyp_upgrade: bool = True,
        ionize_margin_gate: float = 0.0,
        fit_direct_specuni: bool = False,
        specuni_anchor: bool = False,
        base_anchor_col: str = "s2",
    ) -> Arm1WithinFormulaModel:
        """Fit Arm 1 strictly on W1 held-fold training rows (exact listwise softmax NLL)."""
        assert_no_forbidden_features(slots.columns, context="arm1-fit")
        listed_mask = (~slots["written"]).to_numpy()
        listed = slots.filter(~pl.col("written"))
        t_listed = truth_mask[listed_mask].astype(bool)
        extra_cols = tuple(c for c in extra_plugin_cols if c in listed.columns)
        use_direct_su = bool(fit_direct_specuni and (not specuni_anchor) and ("specuni_score" in listed.columns))

        q_weights: dict[int, float] = {}
        if use_class_weights and "cls" in owners.columns:
            cls_counts = owners.group_by("cls").len().to_dict(as_series=False)
            cnt_map = dict(zip(cls_counts["cls"], cls_counts["len"], strict=True))
            for qid, c in owners.select("qid", "cls").iter_rows():
                q_weights[int(qid)] = CLASS_MIX_WEIGHTS.get(c, 0.33) / max(1, cnt_map.get(c, 1)) * owners.height
        else:
            for qid in owners["qid"].to_list():
                q_weights[int(qid)] = 1.0

        dummy = cls(
            0.2, 0.5, 2.0, 0.75, 0.0, (0.5, 0.5, 0.5, 0.3), 0.7, 0.3,
            extra_cols, tuple(0.0 for _ in extra_cols), physics_model,
            ionize_margin_gate=ionize_margin_gate,
            specuni_anchor=specuni_anchor,
            base_anchor_col=base_anchor_col,
        )
        d = dummy._design_listed(listed)

        # Group contiguous (qid, formula) blocks on member rows (matching member_only=True serve!)
        # Note: also include listed C3 rows where truth is listed so physics & c2 learn on C3 too!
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
        r_su_a = d["resid_specuni"][idx_a] if use_direct_su else np.zeros_like(r_phys_a)
        r_w5_a = d["resid_w5"][idx_a]
        P_ext_a = d["P_extra"][idx_a]
        n_ext = P_ext_a.shape[1]

        # Parameter vector (13 + n_ext):
        # [0]=temp_scale (>0, overall softmax temperature; z_s2 stays at 1.0 in score space!),
        # [1]=w_s2_gap_z, [2]=w_c2_lo, [3]=w_c2_span (= w_c2_hi - w_c2_lo >= 0),
        # [4]=alpha_q in [0.5, 1.0],
        # [5]=gate_bias, [6..9]=gate_w(4) >= 0,
        # [10]=w_phys >= 0,
        # [11]=w_w5 >= 0, [12]=w_specuni >= 0 (0 when not use_direct_su), [13..]=extra_plugin_weights >= 0
        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            temp = p[0]
            w_gap, w_lo, w_span, alpha_q = p[1], p[2], p[3], p[4]
            g_b = p[5]
            g_w_vec = p[6:10]
            w_phys, w_w5, w_su = p[10], p[11], p[12]
            ext_w = p[13:]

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
            d_glogit = dU * w_span * c2_sig * g * (1.0 - g)
            grad[5] = float(d_glogit.sum())
            grad[6:10] = R_a.T @ d_glogit
            grad[10] = float(np.dot(dU, r_phys_a))
            grad[11] = float(np.dot(dU, r_w5_a))
            grad[12] = float(np.dot(dU, r_su_a))
            if n_ext:
                grad[13:] = P_ext_a.T @ dU

            # Mild L2 prior centered on natural uninformative monotone anchor (zero H1/NP500 constants)
            w5_prior = 0.1 if float(np.max(np.abs(r_w5_a))) > 0.0 else 0.0
            phys_prior = 0.0 if specuni_anchor else 0.4
            su_prior = 0.4 if use_direct_su else 0.0
            prior = np.array([1.0, 0.2, 0.5, 1.5, 0.85, 0.0, 0.3, 0.3, 0.3, 0.2, phys_prior, w5_prior, su_prior] + [0.0] * n_ext)
            reg = np.full_like(p, l2)
            reg[5:10] = l2_gate
            diff = p - prior
            loss = nll + 0.5 * float(np.sum(reg * diff * diff))
            grad += reg * diff
            return loss, grad

        x0 = np.array(
            [1.0, 0.2, 0.5, 1.5, 0.85, 0.0, 0.3, 0.3, 0.3, 0.2, 0.0 if specuni_anchor else 0.4, 0.1, 0.4 if use_direct_su else 0.0]
            + [0.0] * n_ext,
            dtype=np.float64,
        )
        bounds = [
            (0.2, 5.0),   # temp
            (0.0, 1.0),   # w_s2_top_margin (top-1 only)
            (0.0, 2.0),   # w_c2_lo (unclamped OOD floor)
            (0.0, 2.5),   # w_c2_span >= 0 (unclamped ID span)
            (0.5, 1.0),   # alpha_q
            (-4.0, 4.0),  # gate_bias (absorbs dataset-free landmark offset on W1 OOF)
            (0.0, 2.5),   # gate_pmi_med >= 0
            (0.0, 2.5),   # gate_pmi_max >= 0
            (0.0, 2.5),   # gate_corr_s2_q >= 0
            (0.0, 2.5),   # gate_qmax >= 0
            (0.0, 0.0) if specuni_anchor else (0.0, 2.5),   # w_phys >= 0 (unclamped: W1 OOF chooses physics weight freely)
            (0.0, 1.0),   # w_w5 >= 0
            (0.0, 2.5) if use_direct_su else (0.0, 0.0),    # w_specuni >= 0 (first-class SpecUni weight)
        ] + [(0.0, 2.0)] * n_ext

        res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
        p = res.x
        model_1a = cls(
            w_s2_gap_z=float(p[1]),
            w_c2_lo=float(p[2]),
            w_c2_hi=float(p[2] + p[3]),
            alpha_q=float(p[4]),
            gate_bias=float(p[5]),
            gate_weights=tuple(float(v) for v in p[6:10]),
            w_phys=float(p[10]),
            w_w5=float(p[11]),
            extra_plugin_cols=extra_cols,
            extra_plugin_weights=tuple(float(v) for v in p[13:]),
            physics_model=physics_model,
            ionize_margin_gate=ionize_margin_gate,
            w_specuni=float(p[12]),
            specuni_anchor=specuni_anchor,
            base_anchor_col=base_anchor_col,
        )
        if not fit_hyp_upgrade:
            return model_1a

        # Arm 1b: mask-robust hypothesis upgrade (F0 boost + PurePhysics residual on listed hypotheses)
        mod, _, _, _ = model_1a.apply_to_slots(
            slots, slotfill_weights, upgrade_hypotheses=False, member_only_within_formula=True
        )
        feat = slotfill.features(mod)
        t_df = slots.select("qid", "ik14").with_columns(pl.Series("__true", truth_mask.astype(bool)))
        feat = feat.join(t_df, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
        m_base = slotfill.score(feat, slotfill_weights)
        hyp_mask = feat["hyp"].to_numpy()
        hf = feat.filter(pl.Series(hyp_mask))
        hm_base = m_base[hyp_mask]
        ht = hf["__true"].fill_null(False).to_numpy()
        h_f0_gap = hf["f0_gap"].fill_null(0.0).fill_nan(0.0).to_numpy()
        h_f0_rank = hf["f0_rank"].fill_null(0.0).fill_nan(0.0).to_numpy()
        is_lh = (~hf["written"]).to_numpy()
        h_ref = base_anchor_col if (base_anchor_col in hf.columns) else "s2"
        r_p = centered_residual_within_group(hf, "__p_phys_q", ref_col=h_ref, group=("qid",), clip_val=3.5)
        use_hyp_su = bool(fit_direct_specuni and ("specuni_score" in hf.columns))
        r_su = (
            centered_residual_within_group(hf, "specuni_score", ref_col=h_ref, group=("qid",), clip_val=3.5)
            if use_hyp_su
            else np.zeros(hf.height, dtype=np.float64)
        )
        H_mat = np.column_stack([h_f0_gap, h_f0_rank, np.where(is_lh, r_p, 0.0), np.where(is_lh, r_su, 0.0)])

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
            loss = nll + 0.5 * 0.15 * float(np.dot(hp, hp))
            grad = H_mat.T @ dL + 0.15 * hp
            return loss, grad

        hx0 = np.array([0.12, -0.25, 0.40, 0.40 if use_hyp_su else 0.0], dtype=np.float64)
        hbounds = [(0.0, 1.0), (-1.5, 0.0), (0.0, 2.0), (0.0, 2.0) if use_hyp_su else (0.0, 0.0)]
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
        )


# ==============================================================================
# Pillar 3: Arm 2 — Cross-Channel Absence-Posterior Interleave
# ==============================================================================


@dataclass(frozen=True)
class Arm2CrossChannelInterleave:
    """Calibrated cross-channel merger: ``(1 - pi(q)) * p^M_i`` vs ``pi(q) * p^H_j``.

    Mathematically guarantees strict within-member and within-hypothesis order preservation
    (via monotonic cumulative gap envelope along ``rank_ch``) for ANY input scores.
    Reads ONLY zero-library, scale-invariant, genuine-absence-safe query features for ``pi(q)``.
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Arm2CrossChannelInterleave:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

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
    ) -> dict[str, np.ndarray]:
        n = mod_slots.height
        a_col = anchor_col if (anchor_col in mod_slots.columns) else "s2"
        df = mod_slots.select(
            "qid",
            "ik14",
            "member",
            "written",
            pl.col("release").cast(pl.Float64).fill_nan(None).alias("release"),
            pl.col("s").cast(pl.Float64).fill_nan(None).alias("s"),
            pl.col(a_col).cast(pl.Float64).fill_nan(None).alias("s2"),
            pl.col("f0").cast(pl.Float64).fill_nan(None).alias("f0"),
            pl.coalesce(
                [
                    pl.col(c).cast(pl.Float64).fill_nan(None)
                    for c in ("e2e_p_absent", "specuni_p_absent")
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
            .with_columns(
                rank_ch=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float64),
                s_sd=pl.col("s").std().over("qid").fill_null(1.0).replace(0.0, 1.0),
            )
            .with_columns(
                s_gap_ch=((pl.col("s") - pl.col("s").first().over("qid")) / pl.col("s_sd"))
                .clip(-6.0, 0.0)
                .fill_null(-6.0)
                .fill_nan(-6.0),
            )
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
            m1_rel=pl.col("release").first(),
            m1_f0=pl.col("f0").first(),
            m1_s2=pl.col("s2").first(),
            m2_s2=pl.col("s2").slice(1, 1).first(),
            m_s2_sd=pl.col("s2").std().fill_null(1.0).replace(0.0, 1.0),
            m1_e2e_abs=pl.col("e2e_p_absent").first(),
        )
        h_top = h_df.group_by("qid").agg(
            h1_rel=pl.col("release").first(),
            h1_f0=pl.col("f0").first(),
            h1_m=pl.col("__m").first(),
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
                f0_hm_gap=((pl.col("h1_f0") - pl.col("m1_f0")) / 5.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
                # Centered at 0.5 so missing e2e_p_absent is neutral (0.0), never falsely "0% absent"
                e2e_p_absent_c=(pl.col("m1_e2e_abs").clip(0.0, 1.0) - 0.5).fill_null(0.0).fill_nan(0.0),
                s2_m1_margin_z=((pl.col("m1_s2") - pl.col("m2_s2")) / pl.col("m_s2_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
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

    def score(
        self,
        mod_slots: pl.DataFrame,
        arm1_scores: np.ndarray,
        hyp_m: np.ndarray,
    ) -> tuple[np.ndarray, pl.DataFrame]:
        assert_no_forbidden_features(mod_slots.columns, context="arm2-score")
        arr = self._extract_channel_arrays(mod_slots, arm1_scores, hyp_m, self.pi_feature_names, anchor_col=self.anchor_col)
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
    ) -> Arm2CrossChannelInterleave:
        assert_no_forbidden_features(mod_slots.columns, context="arm2-fit")
        fnames = (
            "inc_slot1_hyp",
            "inc_rank_adv",
            "f0_hm_gap",
            "e2e_p_absent_c",
            "s2_m1_margin_z",
            "h1_m_level",
        )
        arr = cls._extract_channel_arrays(mod_slots, arm1_scores, hyp_m, fnames, anchor_col=anchor_col)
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

        def obj(p: np.ndarray) -> float:
            tau_m, gamma_m, tau_h, gamma_h, pi_b = p[:5]
            pi_w = p[5:]
            loss = 0.0
            for s, e, t_loc, w_q in groups:
                h_seg = hyp_o[s:e]
                lr = log_r_o[s:e]
                gp = gap_o[s:e]
                z_pi = float(pi_b + np.dot(X_o[s], pi_w))
                log_pi = -np.logaddexp(0.0, -z_pi)
                log_1mp = -np.logaddexp(0.0, z_pi)

                raw_m = tau_m * gp[~h_seg] - gamma_m * lr[~h_seg]
                mx_m = float(raw_m.max())
                lse_m = mx_m + np.log(float(np.exp(raw_m - mx_m).sum()))

                raw_h = tau_h * gp[h_seg] - gamma_h * lr[h_seg]
                mx_h = float(raw_h.max())
                lse_h = mx_h + np.log(float(np.exp(raw_h - mx_h).sum()))

                if h_seg[t_loc]:
                    score_t = log_pi + (tau_h * gp[t_loc] - gamma_h * lr[t_loc] - lse_h)
                else:
                    score_t = log_1mp + (tau_m * gp[t_loc] - gamma_m * lr[t_loc] - lse_m)
                loss -= w_q * score_t
            loss /= max(total_w, 1e-12)
            loss += (
                0.5 * l2_pi * float(np.dot(pi_w, pi_w))
                + 0.5 * l2_pi * float((pi_b + 1.0) ** 2)
                + 0.5 * 0.02 * float(np.dot(p[:4] - 1.2, p[:4] - 1.2))
            )
            return float(loss)

        x0 = np.array([0.4, 1.5, 0.5, 1.3, -1.0, 1.5, 0.6, 0.4, 0.5, -0.4, 0.3], dtype=np.float64)
        bounds = [
            (0.0, 3.0),
            (0.3, 4.0),
            (0.0, 3.0),
            (0.3, 4.0),
            (-3.5, 1.5),
            (0.0, 5.0),    # inc_slot1_hyp >= 0
            (0.0, 3.0),    # inc_rank_adv >= 0
            (0.0, 2.5),    # f0_hm_gap >= 0
            (0.0, 3.0),    # e2e_p_absent_c >= 0
            (-3.0, 0.0),   # s2_m1_margin_z <= 0
            (0.0, 2.5),    # h1_m_level >= 0
        ]
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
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
        )


def save_artifact(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


@dataclass(frozen=True)
class UnifiedBundle:
    """Serialized serving bundle combining PurePhysics, Arm 1, and Arm 2."""

    version: str
    pure_physics: PurePhysicsModel
    arm1_within_formula: Arm1WithinFormulaModel
    arm2_cross_channel: Arm2CrossChannelInterleave
    slot_fill_weights_rel: str


def load_bundle(path: Path) -> UnifiedBundle:
    """Load a saved ``model_bundle.json`` artifact for live serving or replay."""
    raw = json.loads(Path(path).read_text())
    return UnifiedBundle(
        version=str(raw["version"]),
        pure_physics=PurePhysicsModel.from_dict(raw["pure_physics"]),
        arm1_within_formula=Arm1WithinFormulaModel.from_dict(raw["arm1_within_formula"]),
        arm2_cross_channel=Arm2CrossChannelInterleave.from_dict(raw["arm2_cross_channel"]),
        slot_fill_weights_rel=str(raw["slot_fill_weights"]),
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
