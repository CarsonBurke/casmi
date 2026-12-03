"""`v11` Clean Meta-Calibrator, Head-Decomposed & Context-Gated Ensemble Fusion.

Directly targets the `18.7 pp` Top-5 -> Top-1 gap diagnosed on unsealed `H1`/`NP500`/`W1`
(93-97% same-formula regioisomer ties + 14-24% noisy `rag_delta` demotions + over-floored `w_c2_lo=0.55`):

  1. **Arm A (`v11-Linear-Clean`):** Formula-local `TreeCross-v2` (`("qid", "hyp", "formula")` z-score,
     preserving cross-formula calibration) + `SEv2-406k` SpecUni + `E2E-TTA` + `Forward-v4.0b`
     (+ drop-in slots for `E2E-v2` / `SpecUni v28`) + `FormulaHead ±20ppm`.
  2. **Arm B (`v11-HeadDecomp + Context-Gated`):** Decomposes `SpecUni` into orthogonal physics
     (`z_su_norag`, `z_su_fwd`, `z_su_inv_ortho`) and query-median-centered `rag_delta` gated smoothly
     by `C1PeakFormer v3` (`c1_prob`) and `SpecEmbed-ANN v2` donor similarity (`ana_s1`), plus
     within-formula cross-family rank-agreement (`rrf_formula`, `top1_votes`, `min_z`, `std_z`).
  3. **Arm C (`v11-OOF-Listwise-Meta`):** Low-DOF, L2-regularized Plackett-Luce (linear / residual MLP)
     and Monotone-Constrained LightGBM meta-rankers over strictly shift-invariant, shard-invariant,
     SwapGuard-safe features, trained strictly OOF on V4-clean `W1` (family-grouped 5-fold CV) and
     applied zero-shot to `H1`, `NP500`, `SwapGuard`, and Kaggle serving.

Hard invariants:
  - ZERO `pc_sids`, ZERO DB popularity priors (`assert_no_forbidden_features`).
  - 100.0% shift-invariant & 2-shard-invariant (strictly per-query operations).
  - Bounded member-only `s2` (`use_s2=True` opt-in ONLY; strictly `0.0` on ALL `hyp` rows).
  - SwapGuard-clean (`perm <= 0.100, med_rho <= 0.250`): zero structure-only features, zero RAG leak.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.v8_unify import assert_no_forbidden_features
from casmi.v10_native.serve import _log_softmax_per_group, _sigmoid, _z_col

# Flagship v11 native SpecEmbed-ANN v2 (406k library_open_v2) SpecUni ensembles (relative to repo root):
V11_FLAGSHIP_SPECUNI_5M_CKPTS: tuple[str, ...] = (
    "runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt",
    "runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt",
)
V11_FLAGSHIP_SPECUNI_6M_CKPTS: tuple[str, ...] = (
    *V11_FLAGSHIP_SPECUNI_5M_CKPTS,
    "runs/specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt",
)
V11_DEFAULT_PL_META_5M_CONFIG: str = "configs/v11_meta_pl_disjw1_5m.json"
V11_DEFAULT_PL_META_6M_CONFIG: str = "configs/v11_meta_pl_disjw1_6m.json"
V11_CLEAN_PHYS_DROP_FEATURES: frozenset[str] = frozenset({"c1_prob", "ana_tan_gated"})

# Exact feature schema for Arm C (tier="phys" is 100% pure-physics SwapGuard-testable;
# tier="full_nos2" adds cross-formula f0/fh + context-gated c2; tier="full_s2" adds member-only s2).
PHYS_META_FEATURES: tuple[str, ...] = (
    # SpecUni head decomposition (channel-level & formula-local)
    "z_su_norag",
    "z_su_fwd",
    "z_su_inv_ortho",
    "zf_su_norag",
    "z_su_rag_delta_c",
    "su_rag_gated_c1",
    "su_rag_gated_ana",
    "su_trunk_min_z",
    "su_trunk_std_z",
    # Orthogonal physics engines (channel-level & formula-local)
    "zf_tcv2",
    "z_tcv7b",
    "zf_tcv7b",
    "z_e2e",
    "zf_e2e",
    "z_fwd40",
    "zf_fwd40",
    # Cross-family rank agreement, upper-tail margins & outlier-resistant consensus
    "eng_rrf_ch",
    "eng_rrf_formula",
    "eng_top1_votes_formula",
    "eng_min_z_formula",
    "eng_std_z_formula",
    "gap_best_su",
    "gap_best_tcv2",
    "gap_best_e2e",
    "gap_best_fwd40",
    "logp_su_norag",
    "logp_e2e",
    "logp_fwd40",
    # Analog / C1 context (strictly 0.0 when absent / SwapGuard)
    "c1_prob",
    "ana_tan_gated",
)

DECISION_EXTRA_FEATURES: tuple[str, ...] = (
    # Cross-formula evidence
    "f0_gap",
    "fh_gap",
    "fh_f0_min_gap",
    # Context-gated c2 (q, pmi)
    "z_q",
    "zf_q",
    "z_pmi",
    "z_q_x_corr",
    "z_q_x_top5_agree",
    "z_q_x_pmi_max",
    # Hypothesis-only writer signal (0.0 on members)
    "z_a_hyp",
)

S2_EXTRA_FEATURES: tuple[str, ...] = (
    # Strictly member-only s2 (0.0 on ALL hyp rows)
    "z_s2_m",
    "zf_s2_m",
    "gap_best_s2_m",
    "z_s2_x_phys_agree",
)

# Strict positive monotonicity constraints (+1 = non-decreasing, 0 = unconstrained)
# Guarantees zero sign-inversion overfitting on core physics & formula channels!
MONOTONE_MAP: dict[str, int] = {
    "z_su_norag": 1,
    "z_su_fwd": 1,
    "z_su_inv_ortho": 1,
    "zf_su_norag": 1,
    "z_su_rag_delta_c": 1,
    "su_rag_gated_c1": 1,
    "su_rag_gated_ana": 1,
    "su_trunk_min_z": 1,
    "su_trunk_std_z": 0,
    "zf_tcv2": 1,
    "z_tcv7b": 1,
    "zf_tcv7b": 1,
    "z_e2e": 1,
    "zf_e2e": 1,
    "z_fwd40": 1,
    "zf_fwd40": 1,
    "eng_rrf_ch": 1,
    "eng_rrf_formula": 1,
    "eng_top1_votes_formula": 1,
    "eng_min_z_formula": 1,
    "eng_std_z_formula": 0,
    "gap_best_su": 1,
    "gap_best_tcv2": 1,
    "gap_best_e2e": 1,
    "gap_best_fwd40": 1,
    "logp_su_norag": 1,
    "logp_e2e": 1,
    "logp_fwd40": 1,
    "c1_prob": 1,
    "ana_tan_gated": 1,
    "f0_gap": 1,
    "fh_gap": 1,
    "fh_f0_min_gap": 1,
    "z_q": 1,
    "zf_q": 1,
    "z_pmi": 1,
    "z_q_x_corr": 0,
    "z_q_x_top5_agree": 0,
    "z_q_x_pmi_max": 0,
    "z_a_hyp": 1,
    "z_s2_m": 1,
    "zf_s2_m": 1,
    "gap_best_s2_m": 1,
    "z_s2_x_phys_agree": 0,
}


@dataclass(frozen=True)
class V11LinearConfig:
    """Arm A: Clean `v11` linear consensus with formula-local `TreeCross-v2` + drop-in slots."""

    w_e2e: float = 0.20
    w_tcv2_fl: float = 0.20  # Formula-local ("qid", "hyp", "formula") z-score for comparative TreeCross-v2
    w_tcv7b: float = 0.0  # Optional cross-formula pointwise TreeCross-v7b (e.g. 0.08 in 50/50 split)
    w_fwd40: float = 0.20
    w_extra_e2e_v2: float = 0.0  # Drop-in slot for E2E-v2 when available
    z_clip: float = 5.0
    specuni_col: str = "specuni_rag"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class V11HeadDecompConfig:
    """Arm B: Head-decomposed `SpecUni` + C1/Donor-gated `rag_delta` + cross-family rank-agreement."""

    # SpecUni internal head weights (replaces collapsed raw specuni_rag!)
    w_su_norag: float = 1.00
    w_su_fwd: float = 0.00
    w_su_inv_ortho: float = 0.15
    w_su_rag_base: float = 0.15  # Baseline centered rag_delta weight when donor/C1 evidence is weak
    w_su_rag_ana: float = 0.45  # Extra rag_delta weight gated by sigmoid((ana_s1 - ana_thresh)/ana_scale)
    w_su_rag_c1: float = 0.60  # Extra rag_delta weight gated by C1PeakFormer v3 c1_prob
    rag_delta_cap: float = 5.0
    ana_s1_thresh: float = 0.60
    ana_s1_scale: float = 0.10
    # Orthogonal physics weights
    w_e2e: float = 0.20
    w_tcv2_fl: float = 0.22
    w_tcv7b: float = 0.08
    w_fwd40: float = 0.20
    # Cross-family consensus / regioisomer tie-breaking
    w_rrf_formula: float = 0.25
    w_min_z_formula: float = 0.10
    w_std_z_penalty: float = 0.05  # Subtracted: penalizes high cross-family disagreement
    w_trunk_std_penalty: float = 0.00
    z_clip: float = 5.0

    def to_dict(self) -> dict:
        return asdict(self)


def _z_formula_local(
    df: pl.DataFrame,
    col: str,
    group: Sequence[str],
    *,
    clip_val: float = 5.0,
) -> np.ndarray:
    """Compute within-`(qid, hyp, formula)` z-score, strictly `0.0` on singleton formulas (n <= 1) or flat SD."""
    if col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    grp = [g for g in group if g in df.columns]
    if "formula" in df.columns and "formula" not in grp:
        grp = [*grp, "formula"]
    if not grp:
        grp = ["qid"]
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    cnt = x.count().over(grp)
    sd = x.std().over(grp)
    z = (
        pl.when((cnt >= 2) & sd.is_finite() & (sd > 1e-12))
        .then(((x - x.mean().over(grp)) / sd).clip(-clip_val, clip_val))
        .otherwise(0.0)
    )
    return df.select(z.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()


def _gap_to_best(values: np.ndarray, grp_keys: np.ndarray, *, clip_val: float = 4.0) -> np.ndarray:
    """For each group, return `val_i - max_{j != i}(val_j)` (positive ONLY for the #1 leader, clipped)."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    order = np.argsort(grp_keys, kind="mergesort")
    g_ord = grp_keys[order]
    v_ord = values[order]
    i = 0
    while i < n:
        j = i + 1
        gi = g_ord[i]
        while j < n and g_ord[j] == gi:
            j += 1
        if j - i >= 2:
            seg = v_ord[i:j]
            idx_max = int(np.argmax(seg))
            v_max = float(seg[idx_max])
            # Second highest value
            v_sec = float(np.max(np.delete(seg, idx_max)))
            gaps = seg - v_max
            gaps[idx_max] = v_max - v_sec
            out[order[i:j]] = np.clip(gaps, -clip_val, clip_val)
        i = j
    return out


def _group_ids_int(df: pl.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Map arbitrary group tuple columns to dense int64 group IDs (preserving row order)."""
    use = [c for c in cols if c in df.columns]
    if not use:
        return np.zeros(df.height, dtype=np.int64)
    if len(use) == 1 and df.schema[use[0]] in (pl.Int64, pl.Int32, pl.UInt32, pl.UInt64):
        return df[use[0]].to_numpy().astype(np.int64, copy=False)
    return (
        df.select(pl.struct(use).rank("dense").cast(pl.Int64).alias("__gid"))["__gid"]
        .to_numpy()
        .astype(np.int64, copy=False)
    )


def _rank_desc_in_group(values: np.ndarray, grp_ids: np.ndarray) -> np.ndarray:
    """Compute 1-based descending rank within each integer group (average-tie safe via stable sort)."""
    n = len(values)
    ranks = np.ones(n, dtype=np.float64)
    if n == 0:
        return ranks
    order = np.lexsort((-values, grp_ids))
    g_ord = grp_ids[order]
    v_ord = values[order]
    i = 0
    while i < n:
        j = i + 1
        gi = g_ord[i]
        while j < n and g_ord[j] == gi:
            j += 1
        # Assign ranks with exact tie handling (mean rank for exact ties so zero-signal columns stay neutral!)
        seg_v = v_ord[i:j]
        seg_len = j - i
        if seg_len > 1 and float(seg_v[0] - seg_v[-1]) <= 1e-12:
            ranks[order[i:j]] = 0.5 * (seg_len + 1.0)
        else:
            r = np.arange(1, seg_len + 1, dtype=np.float64)
            # Collapse exact ties to mean rank
            k = 0
            while k < seg_len:
                m = k + 1
                while m < seg_len and abs(seg_v[m] - seg_v[k]) <= 1e-12:
                    m += 1
                if m - k > 1:
                    r[k:m] = 0.5 * (k + 1 + m)
                k = m
            ranks[order[i:j]] = r
        i = j
    return ranks


def _query_centered_rag_delta(
    df: pl.DataFrame,
    rag_col: str,
    norag_col: str,
    group: Sequence[str],
    *,
    cap: float = 5.0,
) -> np.ndarray:
    """Compute query-median-centered `rag - norag` normalized by group `norag` SD (0.0 when flat/NoRAG)."""
    if rag_col not in df.columns or norag_col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    grp = [g for g in group if g in df.columns] or ["qid"]
    rg = pl.when(pl.col(rag_col).is_finite()).then(pl.col(rag_col).cast(pl.Float64)).otherwise(None)
    nr = pl.when(pl.col(norag_col).is_finite()).then(pl.col(norag_col).cast(pl.Float64)).otherwise(None)
    d = rg - nr
    d_c = d - d.median().over(grp)
    # Normalize by norag SD so delta is in exact same dimensionless unit-SD scale as z_su_norag!
    # When rag == norag (e.g. SwapGuard NoRAG), d_c == 0 identically.
    nr_sd = nr.std().over(grp)
    d_sd = d_c.std().over(grp)
    scaled = (
        pl.when(d_sd.is_finite() & (d_sd > 1e-9) & nr_sd.is_finite() & (nr_sd > 1e-9))
        .then((d_c / nr_sd).clip(-cap, cap))
        .otherwise(0.0)
    )
    return df.select(scaled.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()


def _orthogonal_inv_residual(
    z_norag: np.ndarray,
    z_fwd: np.ndarray,
    grp_ids: np.ndarray,
    *,
    clip_val: float = 5.0,
) -> np.ndarray:
    """Compute per-group orthogonalized inverse/cross-attn residual `z(z_norag - beta_g * z_fwd)`."""
    n = len(z_norag)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or float(np.std(z_fwd)) <= 1e-12:
        return out
    order = np.argsort(grp_ids, kind="mergesort")
    g_ord = grp_ids[order]
    nr_ord = z_norag[order]
    fw_ord = z_fwd[order]
    i = 0
    while i < n:
        j = i + 1
        gi = g_ord[i]
        while j < n and g_ord[j] == gi:
            j += 1
        if j - i >= 3:
            a = nr_ord[i:j]
            b = fw_ord[i:j]
            va = float(np.var(a))
            vb = float(np.var(b))
            if va > 1e-10 and vb > 1e-10:
                cov = float(np.mean((a - a.mean()) * (b - b.mean())))
                beta = float(np.clip(cov / vb, 0.0, 1.5))
                res = a - beta * b
                sd = float(np.std(res))
                if sd > 1e-9:
                    out[order[i:j]] = np.clip((res - res.mean()) / sd, -clip_val, clip_val)
        i = j
    return out


def fuse_v11_linear_consensus(
    scored_slate: pl.DataFrame,
    cfg: V11LinearConfig,
    *,
    group: Sequence[str] = ("qid", "hyp"),
) -> tuple[pl.DataFrame, dict]:
    """Arm A (`v11-Linear-Clean`): within-`(qid, hyp)` consensus with formula-local `TreeCross-v2`."""
    assert_no_forbidden_features(scored_slate.columns, context="v11-linear-consensus")
    n = scored_slate.height
    if n == 0:
        return scored_slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("phys_consensus")), {"rows": 0}
    grp = tuple(g for g in group if g in scored_slate.columns) or ("qid",)
    zc = float(cfg.z_clip)
    raw = _z_col(scored_slate, cfg.specuni_col, grp, clip_val=zc)

    active: list[dict[str, object]] = []
    if cfg.w_e2e != 0.0 and "phys_e2e_tta" in scored_slate.columns:
        raw = raw + float(cfg.w_e2e) * _z_col(scored_slate, "phys_e2e_tta", grp, clip_val=zc)
        active.append({"col": "phys_e2e_tta", "weight": float(cfg.w_e2e), "mode": "group"})
    if cfg.w_tcv2_fl != 0.0 and "phys_tcv2_norag" in scored_slate.columns:
        raw = raw + float(cfg.w_tcv2_fl) * _z_formula_local(scored_slate, "phys_tcv2_norag", grp, clip_val=zc)
        active.append({"col": "phys_tcv2_norag", "weight": float(cfg.w_tcv2_fl), "mode": "formula_local"})
    if cfg.w_tcv7b != 0.0 and "phys_tc_tta_norag" in scored_slate.columns:
        raw = raw + float(cfg.w_tcv7b) * _z_col(scored_slate, "phys_tc_tta_norag", grp, clip_val=zc)
        active.append({"col": "phys_tc_tta_norag", "weight": float(cfg.w_tcv7b), "mode": "group"})
    if cfg.w_fwd40 != 0.0 and "phys_fwd40_bilat" in scored_slate.columns:
        raw = raw + float(cfg.w_fwd40) * _z_col(scored_slate, "phys_fwd40_bilat", grp, clip_val=zc)
        active.append({"col": "phys_fwd40_bilat", "weight": float(cfg.w_fwd40), "mode": "group"})
    if cfg.w_extra_e2e_v2 != 0.0 and "phys_e2e_v2" in scored_slate.columns:
        raw = raw + float(cfg.w_extra_e2e_v2) * _z_col(scored_slate, "phys_e2e_v2", grp, clip_val=zc)
        active.append({"col": "phys_e2e_v2", "weight": float(cfg.w_extra_e2e_v2), "mode": "group"})

    tmp = scored_slate.select(*grp).with_columns(pl.Series("__raw", raw, dtype=pl.Float64))
    cons = _z_col(tmp, "__raw", grp, clip_val=zc)
    if not np.isfinite(cons).all():
        raise RuntimeError("v11 linear consensus produced nonfinite values")
    return scored_slate.with_columns(pl.Series("phys_consensus", cons, dtype=pl.Float64)), {
        "rows": n,
        "group": list(grp),
        "active": active,
    }


def extract_v11_meta_features(
    scored_slate: pl.DataFrame,
    *,
    group: Sequence[str] = ("qid", "hyp"),
    specuni_rag_col: str = "specuni_rag",
    specuni_norag_col: str = "specuni_norag",
    specuni_fwd_col: str = "specuni_fwd",
    per_trunk_norag: Sequence[np.ndarray] | None = None,
    include_decision: bool = True,
    use_s2: bool = False,
    z_clip: float = 5.0,
) -> tuple[np.ndarray, list[str]]:
    """Extract strictly shift-invariant, shard-invariant, SwapGuard-safe `v11` meta-features.

    Returns `(X, feature_names)` where `X` has shape `(N, F)`, float64, guaranteed 100% finite.
    All RAG / C1 / donor features are identically `0.0` when RAG is off (e.g. SwapGuard NoRAG).
    When `use_s2=True`, `s2` features are strictly `0.0` on ALL `hyp=True` rows.
    """
    assert_no_forbidden_features(scored_slate.columns, context="v11-meta-features")
    n = scored_slate.height
    feat_names = list(PHYS_META_FEATURES)
    if include_decision:
        feat_names.extend(DECISION_EXTRA_FEATURES)
    if use_s2:
        feat_names.extend(S2_EXTRA_FEATURES)
    if n == 0:
        return np.zeros((0, len(feat_names)), dtype=np.float64), feat_names

    grp = tuple(g for g in group if g in scored_slate.columns) or ("qid",)
    f_grp = (*grp, "formula") if ("formula" in scored_slate.columns and "formula" not in grp) else grp
    ch_gids = _group_ids_int(scored_slate, grp)
    f_gids = _group_ids_int(scored_slate, f_grp)
    zc = float(z_clip)

    # 1. SpecUni head decomposition
    has_nr = specuni_norag_col in scored_slate.columns
    nr_col = specuni_norag_col if has_nr else specuni_rag_col
    z_su_nr = _z_col(scored_slate, nr_col, grp, clip_val=zc)
    z_su_fwd = _z_col(scored_slate, specuni_fwd_col, grp, clip_val=zc) if specuni_fwd_col in scored_slate.columns else np.zeros(n)
    z_su_inv = _orthogonal_inv_residual(z_su_nr, z_su_fwd, ch_gids, clip_val=zc)
    zf_su_nr = _z_formula_local(scored_slate, nr_col, grp, clip_val=zc)

    if specuni_rag_col in scored_slate.columns and has_nr:
        z_rag_d = _query_centered_rag_delta(scored_slate, specuni_rag_col, specuni_norag_col, grp, cap=zc)
    else:
        z_rag_d = np.zeros(n, dtype=np.float64)

    c1_prob = (
        scored_slate["c1_prob"].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).clip(0.0, 1.0).to_numpy()
        if "c1_prob" in scored_slate.columns
        else np.zeros(n, dtype=np.float64)
    )
    ana_s1 = (
        scored_slate["ana_s1"].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).clip(0.0, 1.0).to_numpy()
        if "ana_s1" in scored_slate.columns
        else np.zeros(n, dtype=np.float64)
    )
    # Gate is 0.0 when ana_s1 == 0.0 (exact SwapGuard NoRAG zero!)
    ana_gate = np.where(ana_s1 > 1e-6, _sigmoid((ana_s1 - 0.55) / 0.10), 0.0)
    su_rag_gated_c1 = c1_prob * z_rag_d
    su_rag_gated_ana = ana_gate * z_rag_d

    if "ana_tan" in scored_slate.columns and float(np.max(ana_s1)) > 1e-6:
        z_ana_tan = _z_col(scored_slate, "ana_tan", grp, clip_val=3.0)
        ana_tan_gated = ana_gate * z_ana_tan
    else:
        ana_tan_gated = np.zeros(n, dtype=np.float64)

    # Multi-trunk SpecUni consensus (min & disagreement SD across trunks)
    if per_trunk_norag is not None and len(per_trunk_norag) >= 2:
        t_zs = []
        for arr_t in per_trunk_norag:
            tmp_t = scored_slate.select(*grp).with_columns(pl.Series("__t", np.asarray(arr_t, dtype=np.float64)))
            t_zs.append(_z_col(tmp_t, "__t", grp, clip_val=zc))
        t_mat = np.stack(t_zs, axis=0)  # (M, N)
        su_trunk_min_z = np.min(t_mat, axis=0)
        su_trunk_std_z = np.std(t_mat, axis=0)
    else:
        su_trunk_min_z = z_su_nr.copy()
        su_trunk_std_z = np.zeros(n, dtype=np.float64)

    # 2. Orthogonal physics engines (drop-in support for `phys_e2e_v2` when `phys_e2e_tta` is absent)
    has_tcv2 = "phys_tcv2_norag" in scored_slate.columns
    has_tcv7b = "phys_tc_tta_norag" in scored_slate.columns
    e2e_col = (
        "phys_e2e_tta"
        if "phys_e2e_tta" in scored_slate.columns
        else ("phys_e2e_v2" if "phys_e2e_v2" in scored_slate.columns else None)
    )
    has_e2e = e2e_col is not None
    has_fwd40 = "phys_fwd40_bilat" in scored_slate.columns

    zf_tcv2 = _z_formula_local(scored_slate, "phys_tcv2_norag", grp, clip_val=zc) if has_tcv2 else np.zeros(n)
    z_tcv7b = _z_col(scored_slate, "phys_tc_tta_norag", grp, clip_val=zc) if has_tcv7b else np.zeros(n)
    zf_tcv7b = _z_formula_local(scored_slate, "phys_tc_tta_norag", grp, clip_val=zc) if has_tcv7b else np.zeros(n)
    z_e2e = _z_col(scored_slate, e2e_col, grp, clip_val=zc) if e2e_col is not None else np.zeros(n)
    zf_e2e = _z_formula_local(scored_slate, e2e_col, grp, clip_val=zc) if e2e_col is not None else np.zeros(n)
    z_fwd40 = _z_col(scored_slate, "phys_fwd40_bilat", grp, clip_val=zc) if has_fwd40 else np.zeros(n)
    zf_fwd40 = _z_formula_local(scored_slate, "phys_fwd40_bilat", grp, clip_val=zc) if has_fwd40 else np.zeros(n)

    # 3. Cross-family rank agreement, upper-tail margins & outlier-resistant consensus
    # Families: SpecUni-NoRAG, TreeCross (v2 if present else v7b), E2E-TTA, Forward-v4.0b
    fam_ch = [z_su_nr]
    fam_fl = [zf_su_nr]
    if has_tcv2:
        fam_ch.append(zf_tcv2)  # formula-local for comparative v2
        fam_fl.append(zf_tcv2)
    elif has_tcv7b:
        fam_ch.append(z_tcv7b)
        fam_fl.append(zf_tcv7b)
    if has_e2e:
        fam_ch.append(z_e2e)
        fam_fl.append(zf_e2e)
    if has_fwd40:
        fam_ch.append(z_fwd40)
        fam_fl.append(zf_fwd40)

    rrf_ch = np.zeros(n, dtype=np.float64)
    for arr in fam_ch:
        rk = _rank_desc_in_group(arr, ch_gids)
        rrf_ch += 1.0 / (3.0 + rk)
    rrf_ch /= float(len(fam_ch))

    rrf_fl = np.zeros(n, dtype=np.float64)
    top1_votes_fl = np.zeros(n, dtype=np.float64)
    for arr in fam_fl:
        rk = _rank_desc_in_group(arr, f_gids)
        rrf_fl += 1.0 / (2.0 + rk)
        top1_votes_fl += (rk <= 1.01).astype(np.float64)
    rrf_fl /= float(len(fam_fl))
    top1_votes_fl /= float(len(fam_fl))

    fl_mat = np.stack(fam_fl, axis=0)
    eng_min_z_fl = np.min(fl_mat, axis=0)
    eng_std_z_fl = np.std(fl_mat, axis=0)

    gap_su = _gap_to_best(z_su_nr, ch_gids, clip_val=4.0)
    gap_tcv2 = _gap_to_best(zf_tcv2, f_gids, clip_val=4.0) if has_tcv2 else np.zeros(n)
    gap_e2e = _gap_to_best(z_e2e, ch_gids, clip_val=4.0) if has_e2e else np.zeros(n)
    gap_fwd40 = _gap_to_best(z_fwd40, ch_gids, clip_val=4.0) if has_fwd40 else np.zeros(n)

    logp_su = np.clip(_log_softmax_per_group(z_su_nr, ch_gids, tau=0.80), -10.0, 0.0)
    logp_e2e = np.clip(_log_softmax_per_group(z_e2e, ch_gids, tau=0.80), -10.0, 0.0) if has_e2e else np.zeros(n)
    logp_fwd40 = np.clip(_log_softmax_per_group(z_fwd40, ch_gids, tau=0.80), -10.0, 0.0) if has_fwd40 else np.zeros(n)

    cols_map: dict[str, np.ndarray] = {
        "z_su_norag": z_su_nr,
        "z_su_fwd": z_su_fwd,
        "z_su_inv_ortho": z_su_inv,
        "zf_su_norag": zf_su_nr,
        "z_su_rag_delta_c": z_rag_d,
        "su_rag_gated_c1": su_rag_gated_c1,
        "su_rag_gated_ana": su_rag_gated_ana,
        "su_trunk_min_z": su_trunk_min_z,
        "su_trunk_std_z": su_trunk_std_z,
        "zf_tcv2": zf_tcv2,
        "z_tcv7b": z_tcv7b,
        "zf_tcv7b": zf_tcv7b,
        "z_e2e": z_e2e,
        "zf_e2e": zf_e2e,
        "z_fwd40": z_fwd40,
        "zf_fwd40": zf_fwd40,
        "eng_rrf_ch": rrf_ch,
        "eng_rrf_formula": rrf_fl,
        "eng_top1_votes_formula": top1_votes_fl,
        "eng_min_z_formula": eng_min_z_fl,
        "eng_std_z_formula": eng_std_z_fl,
        "gap_best_su": gap_su,
        "gap_best_tcv2": gap_tcv2,
        "gap_best_e2e": gap_e2e,
        "gap_best_fwd40": gap_fwd40,
        "logp_su_norag": logp_su,
        "logp_e2e": logp_e2e,
        "logp_fwd40": logp_fwd40,
        "c1_prob": c1_prob,
        "ana_tan_gated": ana_tan_gated,
    }

    # Physics anchor used ONLY for query-level agreement features (corr_phys_q, top5_phys_q_agree, s2_phys_agree)
    phys_anchor = z_su_nr + 0.20 * z_e2e + 0.20 * z_fwd40 + 0.20 * zf_tcv2

    if include_decision:
        # Cross-formula f0 & FormulaHead ±20ppm
        if "f0" in scored_slate.columns:
            f0_v = pl.when(pl.col("f0").is_finite()).then(pl.col("f0").cast(pl.Float64)).otherwise(None)
            f0_gap = (
                scored_slate.select(((f0_v - f0_v.max().over("qid")) / 5.0).clip(-4.0, 0.0).fill_null(0.0).fill_nan(0.0))
                .to_series()
                .to_numpy()
            )
        else:
            f0_gap = np.zeros(n, dtype=np.float64)

        if "fh_logp" in scored_slate.columns:
            fh_v = pl.when(pl.col("fh_logp").is_finite()).then(pl.col("fh_logp").cast(pl.Float64)).otherwise(None)
            has_fh_q = fh_v.is_not_null().any().over("qid")
            fh_gap = (
                scored_slate.select(
                    pl.when(fh_v.is_not_null())
                    .then(((fh_v - fh_v.max().over("qid")) / 5.0).clip(-4.0, 0.0))
                    .when(has_fh_q)
                    .then(pl.lit(-4.0))
                    .otherwise(pl.lit(0.0))
                    .fill_null(0.0)
                    .fill_nan(0.0)
                )
                .to_series()
                .to_numpy()
            )
        else:
            fh_gap = np.zeros(n, dtype=np.float64)

        fh_f0_min = np.minimum(f0_gap, fh_gap)

        z_q = _z_col(scored_slate, "q", ("qid",), clip_val=3.0, null_z=-1.5) if "q" in scored_slate.columns else np.zeros(n)
        zf_q = _z_formula_local(scored_slate, "q", ("qid",), clip_val=3.0) if "q" in scored_slate.columns else np.zeros(n)
        z_pmi = _z_col(scored_slate, "pmi", ("qid",), clip_val=3.0, null_z=-1.5) if "pmi" in scored_slate.columns else np.zeros(n)

        # Query-level c2 reliability signals: corr(phys, q), top-3 q agreement with phys, pmi_max
        if "q" in scored_slate.columns:
            q_expr = pl.when(pl.col("q").is_finite()).then(pl.col("q").cast(pl.Float64)).otherwise(None)
            pmi_expr = (
                pl.when(pl.col("pmi").is_finite()).then(pl.col("pmi").cast(pl.Float64)).otherwise(None)
                if "pmi" in scored_slate.columns
                else pl.lit(None, dtype=pl.Float64)
            )
            rel_in = scored_slate.select("qid", q_expr.alias("__q"), pmi_expr.alias("__pmi")).with_columns(
                pl.Series("__pa", phys_anchor, dtype=pl.Float64)
            )
            rel_q = rel_in.group_by("qid").agg(
                corr_pq=pl.corr("__pa", "__q").fill_null(0.0).fill_nan(0.0).clip(-1.0, 1.0),
                pmi_max=(pl.col("__pmi").max().fill_null(0.0) / 8.0).clip(-3.0, 3.0),
            )
            # Top-3 q candidates' mean physics z-score (sharp detector of whether q's winners agree with physics!)
            top3_q = (
                rel_in.with_row_index("__ord")
                .filter(pl.col("__q").is_not_null())
                .sort(["qid", "__q", "__ord"], descending=[False, True, False], maintain_order=True)
                .group_by("qid", maintain_order=True)
                .head(3)
                .group_by("qid")
                .agg(top3_pa=pl.col("__pa").mean().fill_null(0.0).clip(-2.0, 4.0))
            )
            r_al = (
                scored_slate.select("qid")
                .join(rel_q, on="qid", how="left", maintain_order="left")
                .join(top3_q, on="qid", how="left", maintain_order="left")
            )
            corr_pq = r_al["corr_pq"].fill_null(0.0).fill_nan(0.0).to_numpy()
            pmi_max = r_al["pmi_max"].fill_null(0.0).fill_nan(0.0).to_numpy()
            top3_pa = r_al["top3_pa"].fill_null(0.0).fill_nan(0.0).to_numpy()
        else:
            corr_pq = np.zeros(n, dtype=np.float64)
            pmi_max = np.zeros(n, dtype=np.float64)
            top3_pa = np.zeros(n, dtype=np.float64)

        hyp_mask = scored_slate["hyp"].to_numpy().astype(bool) if "hyp" in scored_slate.columns else np.zeros(n, dtype=bool)
        if "a" in scored_slate.columns and hyp_mask.any():
            z_a_hyp = np.where(hyp_mask, _z_col(scored_slate, "a", ("qid",), clip_val=4.0), 0.0)
        else:
            z_a_hyp = np.zeros(n, dtype=np.float64)

        cols_map.update(
            {
                "f0_gap": f0_gap,
                "fh_gap": fh_gap,
                "fh_f0_min_gap": fh_f0_min,
                "z_q": z_q,
                "zf_q": zf_q,
                "z_pmi": z_pmi,
                "z_q_x_corr": z_q * corr_pq,
                "z_q_x_top5_agree": z_q * top3_pa,
                "z_q_x_pmi_max": z_q * pmi_max,
                "z_a_hyp": z_a_hyp,
            }
        )

    if use_s2:
        hyp_mask = scored_slate["hyp"].to_numpy().astype(bool) if "hyp" in scored_slate.columns else np.zeros(n, dtype=bool)
        m_mask = ~hyp_mask
        if "s2" in scored_slate.columns and m_mask.any():
            s2_m_df = scored_slate.select(
                "qid",
                *(["hyp"] if "hyp" in scored_slate.columns else []),
                *(["formula"] if "formula" in scored_slate.columns else []),
                pl.when(pl.Series(m_mask) & pl.col("s2").cast(pl.Float64).is_finite())
                .then(pl.col("s2").cast(pl.Float64))
                .otherwise(None)
                .alias("__s2_m"),
            )
            z_s2_m = np.where(m_mask, _z_col(s2_m_df, "__s2_m", grp, clip_val=zc), 0.0)
            zf_s2_m = np.where(m_mask, _z_formula_local(s2_m_df, "__s2_m", grp, clip_val=zc), 0.0)
            gap_s2_m = np.where(m_mask, _gap_to_best(z_s2_m, ch_gids, clip_val=4.0), 0.0)
            # Query-level agreement between s2 and physics consensus on members
            s2_rel = (
                scored_slate.select("qid")
                .with_columns(
                    pl.Series("__s2", np.where(m_mask, z_s2_m, np.nan), dtype=pl.Float64),
                    pl.Series("__pa", np.where(m_mask, phys_anchor, np.nan), dtype=pl.Float64),
                )
                .group_by("qid")
                .agg(corr_s2_p=pl.corr("__s2", "__pa").fill_null(0.0).fill_nan(0.0).clip(-1.0, 1.0))
            )
            corr_s2_p = (
                scored_slate.select("qid")
                .join(s2_rel, on="qid", how="left", maintain_order="left")["corr_s2_p"]
                .fill_null(0.0)
                .fill_nan(0.0)
                .to_numpy()
            )
            z_s2_x_agree = np.where(m_mask, z_s2_m * corr_s2_p, 0.0)
        else:
            z_s2_m = np.zeros(n, dtype=np.float64)
            zf_s2_m = np.zeros(n, dtype=np.float64)
            gap_s2_m = np.zeros(n, dtype=np.float64)
            z_s2_x_agree = np.zeros(n, dtype=np.float64)
        cols_map.update(
            {
                "z_s2_m": z_s2_m,
                "zf_s2_m": zf_s2_m,
                "gap_best_s2_m": gap_s2_m,
                "z_s2_x_phys_agree": z_s2_x_agree,
            }
        )

    X = np.column_stack([cols_map[name] for name in feat_names]).astype(np.float64, copy=False)
    if not np.isfinite(X).all():
        bad = int((~np.isfinite(X)).sum())
        raise RuntimeError(f"v11 meta-features produced {bad} nonfinite entries")
    return X, feat_names


def fuse_v11_head_decomp_consensus(
    scored_slate: pl.DataFrame,
    cfg: V11HeadDecompConfig,
    *,
    group: Sequence[str] = ("qid", "hyp"),
    per_trunk_norag: Sequence[np.ndarray] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Arm B (`v11-HeadDecomp + Context-Gated`): head-decomposed SpecUni + gated RAG + cross-family consensus."""
    assert_no_forbidden_features(scored_slate.columns, context="v11-head-decomp")
    n = scored_slate.height
    if n == 0:
        return scored_slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("phys_consensus")), {"rows": 0}
    grp = tuple(g for g in group if g in scored_slate.columns) or ("qid",)
    X, names = extract_v11_meta_features(
        scored_slate,
        group=grp,
        per_trunk_norag=per_trunk_norag,
        include_decision=False,
        use_s2=False,
        z_clip=cfg.z_clip,
    )
    fmap = {k: X[:, i] for i, k in enumerate(names)}
    # Recompute donor gate with configurable threshold/scale
    ana_s1 = (
        scored_slate["ana_s1"].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).clip(0.0, 1.0).to_numpy()
        if "ana_s1" in scored_slate.columns
        else np.zeros(n, dtype=np.float64)
    )
    ana_g = np.where(ana_s1 > 1e-6, _sigmoid((ana_s1 - float(cfg.ana_s1_thresh)) / max(float(cfg.ana_s1_scale), 1e-3)), 0.0)
    rag_d = np.clip(fmap["z_su_rag_delta_c"], -float(cfg.rag_delta_cap), float(cfg.rag_delta_cap))
    rag_term = (float(cfg.w_su_rag_base) + float(cfg.w_su_rag_ana) * ana_g + float(cfg.w_su_rag_c1) * fmap["c1_prob"]) * rag_d

    raw = (
        float(cfg.w_su_norag) * fmap["z_su_norag"]
        + float(cfg.w_su_fwd) * fmap["z_su_fwd"]
        + float(cfg.w_su_inv_ortho) * fmap["z_su_inv_ortho"]
        + rag_term
        + float(cfg.w_e2e) * fmap["z_e2e"]
        + float(cfg.w_tcv2_fl) * fmap["zf_tcv2"]
        + float(cfg.w_tcv7b) * fmap["z_tcv7b"]
        + float(cfg.w_fwd40) * fmap["z_fwd40"]
        + float(cfg.w_rrf_formula) * (fmap["eng_rrf_formula"] * 6.0)
        + float(cfg.w_min_z_formula) * fmap["eng_min_z_formula"]
        - float(cfg.w_std_z_penalty) * fmap["eng_std_z_formula"]
        - float(cfg.w_trunk_std_penalty) * fmap["su_trunk_std_z"]
    )
    tmp = scored_slate.select(*grp).with_columns(pl.Series("__raw", raw, dtype=pl.Float64))
    cons = _z_col(tmp, "__raw", grp, clip_val=float(cfg.z_clip))
    if not np.isfinite(cons).all():
        raise RuntimeError("v11 head-decomp consensus produced nonfinite values")
    return scored_slate.with_columns(pl.Series("phys_consensus", cons, dtype=pl.Float64)), {
        "rows": n,
        "group": list(grp),
        "config": cfg.to_dict(),
    }


def _pack_query_groups(qids: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """Return list of `(row_indices, pos_local_idx)` for queries with >= 2 rows and exactly >= 1 positive."""
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    groups: list[tuple[np.ndarray, int]] = []
    n = len(qids)
    i = 0
    while i < n:
        j = i + 1
        qi = q_ord[i]
        while j < n and q_ord[j] == qi:
            j += 1
        idxs = order[i:j]
        pos = np.where(y[idxs] > 0.5)[0]
        if len(idxs) >= 2 and len(pos) >= 1:
            groups.append((idxs, int(pos[0])))
        i = j
    return groups


class PlackettLuceMetaRanker:
    """Low-DOF, L2-regularized Plackett-Luce listwise linear or residual-MLP meta-ranker.

    Trained strictly with Top-1 listwise cross-entropy + optional hard-rival pairwise margin loss:
      L(q) = -log softmax(s_q / tau)[truth] + margin_w * mean_{j in top-K rivals} softplus(m - (s_truth - s_j))
    Optionally enforces non-negative weights on positive-monotone features (`nonneg_monotone=True`)
    for provable SwapGuard stability and zero sign-inversion overfitting!
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        hidden_dim: int = 0,
        l2_reg: float = 0.05,
        margin_weight: float = 0.35,
        margin_val: float = 0.50,
        hard_top_k: int = 5,
        nonneg_monotone: bool = True,
        lr: float = 0.05,
        steps: int = 350,
    ) -> None:
        self.feature_names = list(feature_names)
        self.hidden_dim = int(hidden_dim)
        self.l2_reg = float(l2_reg)
        self.margin_weight = float(margin_weight)
        self.margin_val = float(margin_val)
        self.hard_top_k = int(hard_top_k)
        self.nonneg_monotone = bool(nonneg_monotone)
        self.lr = float(lr)
        self.steps = int(steps)
        # Standardized params learned on train fold ONLY
        self.feat_mean_: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float64)
        self.feat_std_: np.ndarray = np.ones(len(self.feature_names), dtype=np.float64)
        self.w_: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float64)
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.w2_: np.ndarray | None = None

    def fit(self, X: np.ndarray, qids: np.ndarray, y: np.ndarray) -> PlackettLuceMetaRanker:
        import torch
        import torch.nn.functional as F

        X_f = np.asarray(X, dtype=np.float64)
        groups = _pack_query_groups(np.asarray(qids, dtype=np.int64), np.asarray(y, dtype=np.float64))
        if not groups:
            raise ValueError("PlackettLuceMetaRanker.fit received zero valid truth-present queries")

        # Feature scaling strictly from training fold (zero shift on zero-variance features)
        self.feat_mean_ = np.mean(X_f, axis=0)
        sd = np.std(X_f, axis=0)
        self.feat_std_ = np.where(sd > 1e-6, sd, 1.0)
        Xs = np.clip((X_f - self.feat_mean_) / self.feat_std_, -6.0, 6.0)

        # Pack into padded tensor (Q, C_max, F) for vectorized CPU training (< 2 seconds!)
        Q = len(groups)
        C_max = max(len(idxs) for idxs, _ in groups)
        F_dim = Xs.shape[1]
        X_pad = np.zeros((Q, C_max, F_dim), dtype=np.float32)
        mask = np.zeros((Q, C_max), dtype=np.bool_)
        pos_idx = np.zeros(Q, dtype=np.int64)
        for qi, (idxs, p_loc) in enumerate(groups):
            L = len(idxs)
            X_pad[qi, :L] = Xs[idxs]
            mask[qi, :L] = True
            pos_idx[qi] = p_loc

        xt = torch.from_numpy(X_pad)
        mt = torch.from_numpy(mask)
        pt = torch.from_numpy(pos_idx)
        mono_mask = torch.tensor(
            [1.0 if (self.nonneg_monotone and MONOTONE_MAP.get(fn, 0) > 0) else 0.0 for fn in self.feature_names],
            dtype=torch.float32,
        )

        # Deterministic CPU-only init (never touches global RNG or initializes CUDA)
        gen = torch.Generator(device="cpu").manual_seed(20261203)
        w = (0.05 * mono_mask).clone().detach().requires_grad_(True)
        params = [w]
        W1 = b1 = w2 = None
        if self.hidden_dim > 0:
            W1 = (
                torch.randn(F_dim, self.hidden_dim, generator=gen, dtype=torch.float32) * (0.15 / np.sqrt(F_dim))
            ).detach().requires_grad_(True)
            b1 = torch.zeros(self.hidden_dim, dtype=torch.float32, requires_grad=True)
            w2 = torch.zeros(self.hidden_dim, dtype=torch.float32, requires_grad=True)
            params.extend([W1, b1, w2])

        # Manual CPU-only Adam (avoids torch.optim's accelerator stream check in CPU-only environments)
        m_buf = [torch.zeros_like(p) for p in params]
        v_buf = [torch.zeros_like(p) for p in params]
        b1_a, b2_a, eps_a = 0.9, 0.999, 1e-8
        q_arange = torch.arange(Q, dtype=torch.long)

        for step_i in range(1, self.steps + 1):
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            scores = torch.einsum("qcf,f->qc", xt, w)
            if self.hidden_dim > 0 and W1 is not None and b1 is not None and w2 is not None:
                h = F.silu(torch.matmul(xt, W1) + b1)
                scores = scores + torch.einsum("qch,h->qc", h, w2)
            scores_masked = scores.masked_fill(~mt, -1e9)
            ce_loss = F.cross_entropy(scores_masked, pt)

            loss = ce_loss + self.l2_reg * torch.sum(w * w)
            if self.hidden_dim > 0 and W1 is not None and w2 is not None:
                # Stronger L2 on nonlinear residual so MLP stays low-DOF and never overfits!
                loss = loss + (self.l2_reg * 4.0) * (torch.sum(W1 * W1) + torch.sum(w2 * w2))

            if self.margin_weight > 0.0:
                s_pos = scores_masked[q_arange, pt].unsqueeze(1)  # (Q, 1)
                # Mask out truth itself to find top-K hardest rivals per query
                rival_scores = scores_masked.clone()
                rival_scores[q_arange, pt] = -1e9
                k_eff = min(self.hard_top_k, C_max - 1)
                if k_eff >= 1:
                    top_rivals, _ = torch.topk(rival_scores, k=k_eff, dim=1)
                    valid_r = top_rivals > -1e8
                    m_loss_all = F.softplus(self.margin_val - (s_pos - top_rivals))
                    m_loss = (m_loss_all * valid_r.float()).sum() / valid_r.float().sum().clamp(min=1.0)
                    loss = loss + self.margin_weight * m_loss

            loss.backward()
            bc1 = 1.0 - b1_a**step_i
            bc2 = 1.0 - b2_a**step_i
            with torch.no_grad():
                for p, mb, vb in zip(params, m_buf, v_buf, strict=True):
                    g = p.grad
                    if g is None:
                        continue
                    mb.mul_(b1_a).add_(g, alpha=1.0 - b1_a)
                    vb.mul_(b2_a).addcmul_(g, g, value=1.0 - b2_a)
                    p.addcdiv_(mb / bc1, (vb / bc2).sqrt().add_(eps_a), value=-self.lr)
                if self.nonneg_monotone:
                    w.data = torch.where(mono_mask > 0.5, w.data.clamp(min=0.0), w.data)

        with torch.no_grad():
            self.w_ = torch.where(mono_mask > 0.5, w.data.clamp(min=0.0), w.data).cpu().numpy().astype(np.float64)
            if self.hidden_dim > 0 and W1 is not None and b1 is not None and w2 is not None:
                self.W1_ = W1.detach().cpu().numpy().astype(np.float64)
                self.b1_ = b1.detach().cpu().numpy().astype(np.float64)
                self.w2_ = w2.detach().cpu().numpy().astype(np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_f = np.asarray(X, dtype=np.float64)
        Xs = np.clip((X_f - self.feat_mean_) / self.feat_std_, -6.0, 6.0)
        out = Xs @ self.w_
        if self.hidden_dim > 0 and self.W1_ is not None and self.b1_ is not None and self.w2_ is not None:
            z = Xs @ self.W1_ + self.b1_
            h = z * _sigmoid(z)  # exact SiLU in numpy, zero torch dependency at serving!
            out = out + h @ self.w2_
        return out

    def to_dict(self) -> dict:
        return {
            "kind": "plackett_luce_meta_v11",
            "feature_names": self.feature_names,
            "hidden_dim": self.hidden_dim,
            "l2_reg": self.l2_reg,
            "margin_weight": self.margin_weight,
            "margin_val": self.margin_val,
            "hard_top_k": self.hard_top_k,
            "nonneg_monotone": self.nonneg_monotone,
            "feat_mean": self.feat_mean_.tolist(),
            "feat_std": self.feat_std_.tolist(),
            "w": self.w_.tolist(),
            "W1": self.W1_.tolist() if self.W1_ is not None else None,
            "b1": self.b1_.tolist() if self.b1_ is not None else None,
            "w2": self.w2_.tolist() if self.w2_ is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PlackettLuceMetaRanker:
        obj = cls(
            d["feature_names"],
            hidden_dim=int(d.get("hidden_dim", 0)),
            l2_reg=float(d.get("l2_reg", 0.05)),
            margin_weight=float(d.get("margin_weight", 0.35)),
            margin_val=float(d.get("margin_val", 0.50)),
            hard_top_k=int(d.get("hard_top_k", 5)),
            nonneg_monotone=bool(d.get("nonneg_monotone", True)),
        )
        obj.feat_mean_ = np.asarray(d["feat_mean"], dtype=np.float64)
        obj.feat_std_ = np.asarray(d["feat_std"], dtype=np.float64)
        obj.w_ = np.asarray(d["w"], dtype=np.float64)
        if d.get("W1") is not None:
            obj.W1_ = np.asarray(d["W1"], dtype=np.float64)
            obj.b1_ = np.asarray(d["b1"], dtype=np.float64)
            obj.w2_ = np.asarray(d["w2"], dtype=np.float64)
        return obj

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PlackettLuceMetaRanker:
        return cls.from_dict(json.loads(Path(path).read_text()))


class MonotoneGBDTMetaRanker:
    """Low-DOF, monotone-constrained LightGBM LambdaRank meta-ranker (pure-numpy/LGBM serving).

    Enforces strict `+1` monotonicity on every physics & formula evidence feature so it cannot
    learn inverted shortcuts and stays strictly SwapGuard-clean.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        num_leaves: int = 7,
        min_child_samples: int = 80,
        learning_rate: float = 0.04,
        n_estimators: int = 160,
        reg_lambda: float = 20.0,
        reg_alpha: float = 2.0,
        colsample_bytree: float = 0.80,
        subsample: float = 0.80,
        enforce_monotone: bool = True,
        n_jobs: int = 4,
    ) -> None:
        self.feature_names = list(feature_names)
        self.params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5],
            "lambdarank_truncation_level": 10,
            "num_leaves": int(num_leaves),
            "max_depth": 3,
            "min_child_samples": int(min_child_samples),
            "learning_rate": float(learning_rate),
            "n_estimators": int(n_estimators),
            "reg_lambda": float(reg_lambda),
            "reg_alpha": float(reg_alpha),
            "colsample_bytree": float(colsample_bytree),
            "subsample": float(subsample),
            "subsample_freq": 1,
            "random_state": 20261203,
            "n_jobs": int(n_jobs),
            "verbose": -1,
            "force_col_wise": True,
        }
        if enforce_monotone:
            self.params["monotone_constraints"] = [MONOTONE_MAP.get(fn, 0) for fn in self.feature_names]
        self.booster_ = None

    def fit(self, X: np.ndarray, qids: np.ndarray, y: np.ndarray) -> MonotoneGBDTMetaRanker:
        import lightgbm as lgb

        q_arr = np.asarray(qids, dtype=np.int64)
        y_arr = np.asarray(y, dtype=np.float64)
        X_arr = np.asarray(X, dtype=np.float32)
        groups = _pack_query_groups(q_arr, y_arr)
        keep_idx = np.concatenate([idxs for idxs, _ in groups])
        grp_sizes = [len(idxs) for idxs, _ in groups]
        y_int = (y_arr[keep_idx] > 0.5).astype(np.int32)

        dtrain = lgb.Dataset(
            X_arr[keep_idx],
            label=y_int,
            group=grp_sizes,
            feature_name=self.feature_names,
            free_raw_data=False,
        )
        p = dict(self.params)
        n_est = int(p.pop("n_estimators"))
        self.booster_ = lgb.train(p, dtrain, num_boost_round=n_est)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("MonotoneGBDTMetaRanker must be fit before predict")
        return np.asarray(self.booster_.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


def make_family_kfold(qids: np.ndarray, families: np.ndarray, *, n_splits: int = 5) -> np.ndarray:
    """Deterministic family-grouped K-fold assignment (returns fold id in `[0, n_splits)` per query)."""
    uniq_fams = sorted({str(f) for f in families.tolist()})
    # Greedy balanced assignment by family size so every fold gets equal query count
    fam_counts: dict[str, int] = {}
    for f in families.tolist():
        fs = str(f)
        fam_counts[fs] = fam_counts.get(fs, 0) + 1
    ordered_fams = sorted(uniq_fams, key=lambda f: (-fam_counts[f], f))
    fold_loads = [0] * int(n_splits)
    fam_to_fold: dict[str, int] = {}
    for f in ordered_fams:
        best_k = int(np.argmin(fold_loads))
        fam_to_fold[f] = best_k
        fold_loads[best_k] += fam_counts[f]
    return np.asarray([fam_to_fold[str(f)] for f in families.tolist()], dtype=np.int32)


# Winning closed-form Arm B (`B4_plus_dual_tc`) config validated on unsealed H1/NP500/W1/SwapGuard
V11_DEFAULT_B4_CONFIG = V11HeadDecompConfig(
    w_su_norag=1.00,
    w_su_fwd=0.00,
    w_su_inv_ortho=0.20,
    w_su_rag_base=0.05,
    w_su_rag_ana=0.45,
    w_su_rag_c1=0.80,
    w_e2e=0.20,
    w_tcv2_fl=0.25,
    w_tcv7b=0.08,
    w_fwd40=0.20,
    w_rrf_formula=0.35,
    w_min_z_formula=0.15,
    w_std_z_penalty=0.08,
)


def fuse_v11_hybrid_consensus(
    scored_slate: pl.DataFrame,
    *,
    b4_cfg: V11HeadDecompConfig = V11_DEFAULT_B4_CONFIG,
    pl_ranker: PlackettLuceMetaRanker | Path | str | None = None,
    pl_weight: float = 0.50,
    group: Sequence[str] = ("qid", "hyp"),
    per_trunk_norag: Sequence[np.ndarray] | None = None,
    z_clip: float = 5.0,
) -> tuple[pl.DataFrame, dict]:
    """Winning `v11` Tier-1 physics + analog meta-consensus (`B4_plus_dual_tc` + optional OOF Plackett-Luce).

    When `pl_ranker` is None, returns pure closed-form `B4_plus_dual_tc` (`fuse_v11_head_decomp_consensus`).
    When `pl_ranker` is provided (either a `PlackettLuceMetaRanker` or path to a JSON config such as
    `configs/v11_meta_pl_disjw1_5m.json`), computes the equal-variance `(1 - pl_weight) * z(B4) + pl_weight * z(PL)`
    consensus re-standardized to exact unit SD within `group`, ready for `allocate_v10_native_slots`.

    100% shift-invariant, 0.0 ULP 2-shard parity, zero torch dependency at serving time, zero `pc_sids`.
    """
    assert_no_forbidden_features(scored_slate.columns, context="v11-hybrid-consensus")
    n = scored_slate.height
    grp = tuple(g for g in group if g in scored_slate.columns) or ("qid",)
    b4_df, b4_tel = fuse_v11_head_decomp_consensus(
        scored_slate, b4_cfg, group=grp, per_trunk_norag=per_trunk_norag
    )
    if n == 0 or pl_ranker is None or float(pl_weight) <= 0.0:
        return b4_df, {"mode": "v11_b4_only", "group": list(grp), "b4": b4_tel}

    ranker = pl_ranker if isinstance(pl_ranker, PlackettLuceMetaRanker) else PlackettLuceMetaRanker.load(pl_ranker)
    X_all, all_names = extract_v11_meta_features(
        scored_slate,
        group=grp,
        per_trunk_norag=per_trunk_norag,
        include_decision=False,
        use_s2=False,
        z_clip=z_clip,
    )
    name_to_idx = {k: i for i, k in enumerate(all_names)}
    missing = [fn for fn in ranker.feature_names if fn not in name_to_idx]
    if missing:
        raise ValueError(f"v11 hybrid consensus missing Plackett-Luce features: {missing}")
    X_sub = X_all[:, [name_to_idx[fn] for fn in ranker.feature_names]]
    pl_raw = ranker.predict(X_sub)

    w_pl = float(np.clip(pl_weight, 0.0, 1.0))
    tmp = scored_slate.select(*grp).with_columns(
        pl.Series("__b4", b4_df["phys_consensus"].to_numpy(), dtype=pl.Float64),
        pl.Series("__pl", pl_raw, dtype=pl.Float64),
    )
    z_b4 = _z_col(tmp, "__b4", grp, clip_val=z_clip)
    z_pl = _z_col(tmp, "__pl", grp, clip_val=z_clip)
    comb = (1.0 - w_pl) * z_b4 + w_pl * z_pl
    cons = _z_col(
        scored_slate.select(*grp).with_columns(pl.Series("__comb", comb, dtype=pl.Float64)),
        "__comb",
        grp,
        clip_val=z_clip,
    )
    if not np.isfinite(cons).all():
        raise RuntimeError("v11 hybrid consensus produced nonfinite values")
    return b4_df.with_columns(pl.Series("phys_consensus", cons, dtype=pl.Float64)), {
        "mode": "v11_hybrid_b4_pl",
        "pl_weight": w_pl,
        "pl_n_features": len(ranker.feature_names),
        "group": list(grp),
        "b4": b4_tel,
    }
