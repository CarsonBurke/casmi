"""Independent Out-of-Fold Search-Calibrated Challenger Verifier (`SpecWorld GC v5`).

Architectural design:
  - Strictly **5-fold family-grouped OOF** (`casmi.v8_unify.decision.make_family_folds`) with
    **nested inner-fold threshold calibration** (zero H1, NP500, z_np, or H2 tuning!).
  - Low-DOF L2-regularized logistic verifier (`<= 14` physically grounded features, ZERO LightGBM,
    ZERO `in_library`, ZERO `pc_sids` — enforced fail-closed!).
  - Trained directly on **hard negatives actually selected by `GC v5` search**, INCLUDING
    **DB-present queries (`W1 C1/C2/EnvNP_DB`) where EVERY generated proposal is wrong**,
    calibrated directly against the actual issued incumbent (`Fwd6b + E2Ev10.2 + E2Ev2 +
    SpecEmbed-v3` big-endian analog-Tanimoto + `fit_gate`).
  - Protects DB Rank-1 (`0` R1 theft on `H1`, `<= 1` on `NP500`, `0` regression on `W1_EnvNP_DB`)
    via C1 lock + calibrated Rank-1 gate + Rank-2..K slot placement so strong challengers enter at
    Ranks 1–3 on DB-absent queries without stealing Rank-1 on DB-present queries.

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, ZERO `in_library`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize

BANNED_VERIFIER_FEATURES: frozenset[str] = frozenset(
    {
        "in_library",
        "f_in_library",
        "pc_sids",
        "log_pc_sids",
    }
)

VERIFIER_FEATURE_NAMES: tuple[str, ...] = (
    # Candidate-local physics advantage vs issued incumbent (Forward-v6b LCE & explained)
    "d_fwd6_lce_vs_m1_z",
    "d_fwd6_lce_vs_mmax_z",
    "d_fwd6_expl_vs_m1",
    "abs_fwd6_expl_h",
    "h_margin_vs_h2_z",
    "h_rel_to_h1_z",
    # Incumbent certainty & spectral-fit context (Fwd6b + E2Ev10.2 + E2Ev2 + SpecEmbed-v3 + C1)
    "inc_fit_gate",
    "inc_c1_m1_prob",
    "inc_e2e_v10_gap",
    "inc_e2e_v2_gap",
    "inc_mem_ent",
    "inc_se3_anb_m1",
    # Formula coherence & candidate provenance
    "h_fh_gap",
    "is_local_move",
)


def assert_clean_verifier_features(feature_names: Sequence[str]) -> None:
    """Fail closed if any forbidden feature (`in_library`, `pc_sids`) appears."""
    bad = [
        c
        for c in feature_names
        if c in BANNED_VERIFIER_FEATURES or "pc_sids" in str(c) or "in_library" in str(c)
    ]
    if bad:
        raise ValueError(f"Forbidden verifier feature(s) detected: {bad}")


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))


@dataclass(frozen=True)
class ChallengerVerifierConfig:
    """Hyperparameters & calibrated issuance thresholds for the OOF Challenger Verifier."""

    feature_names: tuple[str, ...] = VERIFIER_FEATURE_NAMES
    l2_reg: float = 0.05
    db_present_neg_weight: float = 2.0
    c3_neg_weight: float = 1.0
    c3_pos_weight: float = 4.0
    fwd6_sd_floor: float = 1.8
    # Calibrated issuance rules (tuned strictly on nested inner W1 OOF folds)
    c1_lock_thresh: float = 0.80
    r1_prob_thresh: float = 0.85
    r1_min_d_fwd6_z: float = 1.40
    r1_min_abs_expl: float = 0.40
    r2_prob_thresh: float = 0.50
    r2_min_d_fwd6_z: float = 0.25
    r2_min_abs_expl: float = 0.25
    tail_prob_thresh: float = 0.20
    tail_min_d_fwd6_z: float = -0.50
    max_r2_slots: int = 3
    max_total_slots_db_present: int = 10
    max_total_slots_empty_db: int = 25
    # SwapGuard absolute-fit floor: suppress challengers when spectrum explains almost nothing
    swapguard_min_abs_expl: float = 0.10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChallengerVerifierModel:
    """Fitted low-DOF logistic challenger verifier with standardization stats."""

    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    cfg: ChallengerVerifierConfig

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert_clean_verifier_features(self.feature_names)
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.maximum(np.asarray(self.std, dtype=np.float64), 1e-6)
        w = np.asarray(self.weights, dtype=np.float64)
        z = np.clip((arr - mu) / sd, -8.0, 8.0)
        return _sigmoid(z @ w + float(self.bias))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": list(self.mean),
            "std": list(self.std),
            "weights": list(self.weights),
            "bias": float(self.bias),
            "cfg": self.cfg.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ChallengerVerifierModel:
        cfg_d = dict(d.get("cfg", {}))
        if "feature_names" in cfg_d and isinstance(cfg_d["feature_names"], list):
            cfg_d["feature_names"] = tuple(cfg_d["feature_names"])
        return cls(
            feature_names=tuple(str(x) for x in d["feature_names"]),
            mean=tuple(float(x) for x in d["mean"]),
            std=tuple(float(x) for x in d["std"]),
            weights=tuple(float(x) for x in d["weights"]),
            bias=float(d["bias"]),
            cfg=ChallengerVerifierConfig(**cfg_d),
        )


# ---------------------------------------------------------------------------
# Feature Extraction: Paired (Challenger h, Issued DB Incumbent Slate)
# ---------------------------------------------------------------------------


def _robust_upper_sd(vals: np.ndarray, floor: float) -> float:
    fin = vals[np.isfinite(vals)]
    if len(fin) < 2:
        return float(floor)
    med = float(np.median(fin))
    q75 = float(np.percentile(fin, 75))
    iqr_sd = 1.4826 * max(0.0, q75 - med)
    emp_sd = float(np.std(fin))
    return float(max(emp_sd, iqr_sd, floor))


def _softmax_entropy(scores: np.ndarray, top_k: int = 25) -> float:
    fin = scores[np.isfinite(scores)]
    if len(fin) <= 1:
        return 0.0
    if len(fin) > top_k:
        fin = np.sort(fin)[-top_k:]
    shifted = fin - float(np.max(fin))
    p = np.exp(np.clip(shifted, -30.0, 0.0))
    p = p / max(float(p.sum()), 1e-12)
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    return float(ent / max(math.log(len(p)), 1e-6))


def compute_incumbent_context(
    db_df: pl.DataFrame,
    *,
    rank_col: str = "base_score",
    c1_min_peaks: int = 2,
    fwd6_sd_floor: float = 1.8,
) -> dict[int, dict[str, float]]:
    """Summarize each query's issued DB incumbent slate using ONLY clean slim signals.

    Reads: `fwd6_lce_bilat`, `fwd6_explained`, `e2e_score` (or `e2e_tta_score`), `e2e_v2_score`,
    `c1_prob`/`c1_max_n_matched`, `ana_lib_cos_tan` (SpecEmbed-v3 big-endian analog-Tanimoto),
    and `rank_col` (the actual issued incumbent ranking score).
    NEVER reads `in_library` or `pc_sids`!
    """
    if db_df.is_empty():
        return {}
    cols = set(db_df.columns)
    use_rank_col = rank_col if rank_col in cols else ("u_member" if "u_member" in cols else "fwd6_lce_bilat")
    e2e10_col = "e2e_tta_score" if "e2e_tta_score" in cols else ("e2e_score" if "e2e_score" in cols else None)
    e2e2_col = "e2e_v2_score" if "e2e_v2_score" in cols else None
    anb_col = "ana_lib_cos_tan" if "ana_lib_cos_tan" in cols else ("ana_lib_max" if "ana_lib_max" in cols else None)

    ctx: dict[int, dict[str, float]] = {}
    mk_col = "metric_key" if "metric_key" in cols else ("key" if "key" in cols else None)
    for (qid,), grp in db_df.group_by(["qid"], maintain_order=False):
        q = int(qid)
        rk = grp[use_rank_col].cast(pl.Float64).fill_nan(None).to_numpy()
        valid_rk = np.where(np.isfinite(rk), rk, -1e9)
        f6 = (
            grp["fwd6_lce_bilat"].cast(pl.Float64).fill_nan(None).to_numpy()
            if "fwd6_lce_bilat" in cols
            else np.full(grp.height, np.nan)
        )
        f6_exp = (
            grp["fwd6_explained"].cast(pl.Float64).fill_nan(None).to_numpy()
            if "fwd6_explained" in cols
            else np.full(grp.height, np.nan)
        )
        e10_arr = (
            grp[e2e10_col].cast(pl.Float64).fill_nan(None).to_numpy()
            if e2e10_col is not None
            else np.full(grp.height, np.nan)
        )
        e2_arr = (
            grp[e2e2_col].cast(pl.Float64).fill_nan(None).to_numpy()
            if e2e2_col is not None
            else np.full(grp.height, np.nan)
        )
        # Per-row verified C1 probability (used both for tie-breaking and max-C1 preservation across duplicate keys!)
        if "c1_prob" in cols:
            c1_raw = grp["c1_prob"].cast(pl.Float64).fill_nan(None).to_numpy()
            if "c1_max_n_matched" in cols:
                c1_nm_raw = grp["c1_max_n_matched"].cast(pl.Int32).fill_null(0).to_numpy()
                c1_ver_arr = np.where(np.isfinite(c1_raw) & (c1_nm_raw >= int(c1_min_peaks)), c1_raw, 0.0)
            else:
                c1_ver_arr = np.where(np.isfinite(c1_raw), c1_raw, 0.0)
        else:
            c1_ver_arr = np.zeros(grp.height, dtype=np.float64)

        # P2 #3/#4 + R4 P1: filter blank keys & deduplicate by canonical metric_key identically to issuance,
        # preserving max verified C1 across all non-blank rows and breaking ties deterministically!
        non_blank_indices: list[int] = []
        if mk_col is not None:
            mks_q = [str(m or "") for m in grp[mk_col].cast(pl.String).to_list()]
            best_by_mk: dict[str, tuple[tuple[float, float, float, float, float, float], int]] = {}
            for idx, mk in enumerate(mks_q):
                if not mk:
                    continue
                non_blank_indices.append(idx)
                f6_v = float(f6[idx]) if np.isfinite(f6[idx]) else -1e9
                ex_v = float(f6_exp[idx]) if np.isfinite(f6_exp[idx]) else -1e9
                e10_v = float(e10_arr[idx]) if np.isfinite(e10_arr[idx]) else -1e9
                e2_v = float(e2_arr[idx]) if np.isfinite(e2_arr[idx]) else -1e9
                c1_v = float(c1_ver_arr[idx])
                key_tuple = (float(valid_rk[idx]), f6_v, ex_v, e10_v, e2_v, c1_v)
                prev = best_by_mk.get(mk)
                if prev is None or key_tuple > prev[0]:
                    best_by_mk[mk] = (key_tuple, idx)
            if not best_by_mk:
                continue
            dedup_indices = [idx for _, (_, idx) in sorted(best_by_mk.items(), key=lambda kv: (-kv[1][0][0], kv[0]))]
        else:
            non_blank_indices = list(range(grp.height))
            dedup_indices = sorted(range(grp.height), key=lambda idx: -float(valid_rk[idx]))

        top1 = int(dedup_indices[0])
        top2 = int(dedup_indices[1]) if len(dedup_indices) >= 2 else top1
        dedup_arr = np.asarray(dedup_indices, dtype=np.int64)
        f6_dedup = f6[dedup_arr]
        rk_dedup = rk[dedup_arr]
        f6_fin = f6_dedup[np.isfinite(f6_dedup)]
        f6_sd = _robust_upper_sd(f6_fin, fwd6_sd_floor)
        f6_m1 = float(f6[top1]) if np.isfinite(f6[top1]) else (float(np.max(f6_fin)) if len(f6_fin) else 0.0)
        f6_mmax = float(np.max(f6_fin)) if len(f6_fin) else f6_m1
        f6_exp_m1 = float(f6_exp[top1]) if np.isfinite(f6_exp[top1]) else 0.0

        # C1 library confirmation: max verified C1 across ALL non-blank rows (never dropped by dedupe!)
        c1_m1 = float(np.max(c1_ver_arr[np.asarray(non_blank_indices, dtype=np.int64)])) if non_blank_indices else 0.0

        # E2E-v10.2 and E2E-v2 incumbent gaps & absolute fit
        e10_gap = 0.0
        e10_m1 = 0.0
        if e2e10_col is not None:
            e10 = grp[e2e10_col].cast(pl.Float64).fill_nan(None).to_numpy()
            if np.isfinite(e10[top1]):
                e10_m1 = float(e10[top1])
                if top2 != top1 and np.isfinite(e10[top2]):
                    e10_gap = float(np.clip(e10[top1] - e10[top2], -5.0, 5.0))

        e2_gap = 0.0
        e2_m1 = 0.0
        if e2e2_col is not None:
            e2 = grp[e2e2_col].cast(pl.Float64).fill_nan(None).to_numpy()
            if np.isfinite(e2[top1]):
                e2_m1 = float(e2[top1])
                if top2 != top1 and np.isfinite(e2[top2]):
                    e2_gap = float(np.clip(e2[top1] - e2[top2], -5.0, 5.0))

        # SpecEmbed-v3 big-endian analog-Tanimoto of top DB incumbent
        anb_m1 = 0.0
        if anb_col is not None:
            anb = grp[anb_col].cast(pl.Float64).fill_nan(None).to_numpy()
            if np.isfinite(anb[top1]):
                anb_m1 = float(np.clip(anb[top1], 0.0, 1.0))

        # Absolute incumbent spectral-fit gate (scan-count invariant)
        # Combines explained fraction + E2E-v10.2 + E2E-v2 sigmoids into [0, 1]
        fit_gate = float(
            0.50 * np.clip(f6_exp_m1, 0.0, 1.0)
            + 0.30 * float(_sigmoid(0.5 * e10_m1))
            + 0.20 * float(_sigmoid(0.5 * e2_m1))
        )

        ctx[q] = {
            "m_cnt": float(len(dedup_indices)),
            "f6_m1": f6_m1,
            "f6_mmax": f6_mmax,
            "f6_sd": f6_sd,
            "f6_exp_m1": float(np.clip(f6_exp_m1, 0.0, 1.0)),
            "inc_c1_m1_prob": float(np.clip(c1_m1, 0.0, 1.0)),
            "inc_e2e_v10_gap": e10_gap,
            "inc_e2e_v2_gap": e2_gap,
            "inc_mem_ent": _softmax_entropy(rk_dedup),
            "inc_se3_anb_m1": anb_m1,
            "inc_fit_gate": fit_gate,
            "base_m1_score": float(valid_rk[top1]),
        }
    return ctx


def build_challenger_feature_matrix(
    cand_df: pl.DataFrame,
    incumbent_ctx: Mapping[int, Mapping[str, float]],
    *,
    feature_names: Sequence[str] = VERIFIER_FEATURE_NAMES,
    fwd6_sd_floor: float = 1.8,
) -> np.ndarray:
    """Build `(N_cand, F)` feature matrix for novel challengers against each query's issued incumbent."""
    assert_clean_verifier_features(feature_names)
    n = cand_df.height
    if n == 0:
        return np.zeros((0, len(feature_names)), dtype=np.float64)

    cols = set(cand_df.columns)
    qids = cand_df["qid"].cast(pl.Int64).to_numpy()
    f6 = (
        cand_df["fwd6_lce_bilat"].cast(pl.Float64).fill_nan(None).to_numpy()
        if "fwd6_lce_bilat" in cols
        else np.full(n, np.nan)
    )
    f6_exp = (
        cand_df["fwd6_explained"].cast(pl.Float64).fill_nan(None).to_numpy()
        if "fwd6_explained" in cols
        else np.zeros(n, dtype=np.float64)
    )
    fh_gap = (
        cand_df["fh_gap"].cast(pl.Float64).fill_nan(None).to_numpy()
        if "fh_gap" in cols
        else np.zeros(n, dtype=np.float64)
    )
    if "in_local_move" in cols:
        is_local = cand_df["in_local_move"].fill_null(False).to_numpy().astype(np.float64)
    elif "gc_v5_source" in cols:
        is_local = np.array(
            [1.0 if "local" in str(s or "").lower() else 0.0 for s in cand_df["gc_v5_source"].to_list()],
            dtype=np.float64,
        )
    else:
        is_local = np.zeros(n, dtype=np.float64)

    # Precompute top-1 and top-2 challenger Fwd6b per query
    q_h1: dict[int, float] = {}
    q_h2: dict[int, float] = {}
    q_to_idx: dict[int, list[int]] = {}
    for i, q in enumerate(qids.tolist()):
        q_to_idx.setdefault(q, []).append(i)
    for q, idxs in q_to_idx.items():
        vals = f6[idxs]
        fin = vals[np.isfinite(vals)]
        if len(fin) == 0:
            q_h1[q] = 0.0
            q_h2[q] = 0.0
        elif len(fin) == 1:
            q_h1[q] = float(fin[0])
            q_h2[q] = float(fin[0])
        else:
            s_fin = np.sort(fin)
            q_h1[q] = float(s_fin[-1])
            q_h2[q] = float(s_fin[-2])

    feats: dict[str, np.ndarray] = {name: np.zeros(n, dtype=np.float64) for name in VERIFIER_FEATURE_NAMES}
    for i in range(n):
        q = int(qids[i])
        c = incumbent_ctx.get(q)
        fi = float(f6[i]) if np.isfinite(f6[i]) else 0.0
        expi = float(np.clip(f6_exp[i], 0.0, 1.0)) if np.isfinite(f6_exp[i]) else 0.0
        fhg = float(np.clip(fh_gap[i], -10.0, 10.0)) if np.isfinite(fh_gap[i]) else 0.0

        if c is None:
            sd = float(fwd6_sd_floor)
            f6_m1 = fi - 2.0 * sd
            f6_mmax = f6_m1
            f6_exp_m1 = 0.0
            inc_fit = 0.0
            c1_p = 0.0
            e10_g = 0.0
            e2_g = 0.0
            ent = 1.0
            anb = 0.0
        else:
            sd = float(max(c["f6_sd"], fwd6_sd_floor))
            f6_m1 = float(c["f6_m1"])
            f6_mmax = float(c["f6_mmax"])
            f6_exp_m1 = float(c["f6_exp_m1"])
            inc_fit = float(c["inc_fit_gate"])
            c1_p = float(c["inc_c1_m1_prob"])
            e10_g = float(c["inc_e2e_v10_gap"])
            e2_g = float(c["inc_e2e_v2_gap"])
            ent = float(c["inc_mem_ent"])
            anb = float(c["inc_se3_anb_m1"])

        h1 = q_h1[q]
        h2 = q_h2[q]
        # Margin of this candidate vs best OTHER challenger
        other_best = h2 if abs(fi - h1) < 1e-12 else h1

        feats["d_fwd6_lce_vs_m1_z"][i] = float(np.clip((fi - f6_m1) / sd, -6.0, 6.0))
        feats["d_fwd6_lce_vs_mmax_z"][i] = float(np.clip((fi - f6_mmax) / sd, -6.0, 6.0))
        feats["d_fwd6_expl_vs_m1"][i] = float(np.clip(expi - f6_exp_m1, -1.0, 1.0))
        feats["abs_fwd6_expl_h"][i] = expi
        feats["h_margin_vs_h2_z"][i] = float(np.clip((fi - other_best) / sd, -4.0, 4.0))
        feats["h_rel_to_h1_z"][i] = float(np.clip((fi - h1) / sd, -6.0, 0.0))
        feats["inc_fit_gate"][i] = inc_fit
        feats["inc_c1_m1_prob"][i] = c1_p
        feats["inc_e2e_v10_gap"][i] = e10_g
        feats["inc_e2e_v2_gap"][i] = e2_g
        feats["inc_mem_ent"][i] = ent
        feats["inc_se3_anb_m1"][i] = anb
        feats["h_fh_gap"][i] = fhg
        feats["is_local_move"][i] = float(is_local[i])

    out = np.column_stack([feats[name] for name in feature_names])
    return np.nan_to_num(out, nan=0.0, posinf=6.0, neginf=-6.0)


# ---------------------------------------------------------------------------
# Low-DOF L2-Regularized Logistic Verifier Training & 5-Fold Family OOF
# ---------------------------------------------------------------------------


def fit_challenger_verifier_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    *,
    cfg: ChallengerVerifierConfig | None = None,
) -> ChallengerVerifierModel:
    """Fit one low-DOF L2-regularized logistic challenger verifier fold via L-BFGS-B."""
    use_cfg = cfg if cfg is not None else ChallengerVerifierConfig()
    assert_clean_verifier_features(use_cfg.feature_names)
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    sw = np.asarray(sample_weights, dtype=np.float64)
    sw_sum = max(float(sw.sum()), 1e-12)
    sw_norm = sw / sw_sum

    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    xz = np.clip((x - mu) / sd, -8.0, 8.0)
    d = xz.shape[1]
    l2 = float(use_cfg.l2_reg)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        logits = xz @ w + b
        p = _sigmoid(logits)
        # Numerically stable weighted binary cross-entropy
        loss_vec = np.logaddexp(0.0, logits) - y * logits
        loss = float(np.sum(sw_norm * loss_vec)) + 0.5 * l2 * float(np.dot(w, w))
        diff = sw_norm * (p - y)
        grad_w = xz.T @ diff + l2 * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    init = np.zeros(d + 1, dtype=np.float64)
    # Initialize bias to weighted log-odds
    pos_rate = float(np.clip(np.sum(sw_norm * y), 1e-4, 1.0 - 1e-4))
    init[d] = math.log(pos_rate / (1.0 - pos_rate))
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    theta = res.x
    return ChallengerVerifierModel(
        feature_names=tuple(use_cfg.feature_names),
        mean=tuple(float(v) for v in mu),
        std=tuple(float(v) for v in sd),
        weights=tuple(float(v) for v in theta[:d]),
        bias=float(theta[d]),
        cfg=use_cfg,
    )


def calibrate_thresholds_nested(
    val_probs: np.ndarray,
    val_d_fwd6_z: np.ndarray,
    val_abs_expl: np.ndarray,
    val_c1_prob: np.ndarray,
    val_qids: np.ndarray,
    val_is_true: np.ndarray,
    val_is_db_present: np.ndarray,
    *,
    base_cfg: ChallengerVerifierConfig,
    max_db_r1_theft_rate: float = 0.0,
) -> ChallengerVerifierConfig:
    """Calibrate Rank-1 and Rank-2 verifier thresholds strictly on an inner validation fold.

    Maximizes estimated C3 MRR gain subject to strict DB-present Rank-1 theft protection.
    """
    q_to_rows: dict[int, list[int]] = {}
    for i, q in enumerate(val_qids.tolist()):
        q_to_rows.setdefault(q, []).append(i)

    db_qids = [q for q, idxs in q_to_rows.items() if bool(val_is_db_present[idxs[0]])]
    c3_qids = [q for q, idxs in q_to_rows.items() if not bool(val_is_db_present[idxs[0]])]
    n_db = max(1, len(db_qids))

    # P1 #5: calibrate strictly on the actual ELIGIBLE challenger that issuance can promote!
    r1_eff_expl = max(float(base_cfg.r1_min_abs_expl), float(base_cfg.swapguard_min_abs_expl))
    r2_eff_expl = max(float(base_cfg.r2_min_abs_expl), float(base_cfg.swapguard_min_abs_expl))

    def _best_eligible_idx(idxs: list[int], min_dz: float, min_expl: float) -> int | None:
        elig = [
            i
            for i in idxs
            if float(val_d_fwd6_z[i]) >= min_dz and float(val_abs_expl[i]) >= min_expl
        ]
        if not elig:
            return None
        return max(elig, key=lambda i: (float(val_probs[i]), float(val_d_fwd6_z[i])))

    # P1 #1: fail-closed default 1.01 disables Rank-1 promotion if NO threshold satisfies theft limit!
    best_r1 = 1.01
    best_r1_score = -1e9
    r1_grid = (0.70, 0.78, 0.84, 0.88, 0.92, 0.95, 0.97, 0.99)
    for r1_t in r1_grid:
        db_thefts = 0
        for q in db_qids:
            idxs = q_to_rows[q]
            if float(val_c1_prob[idxs[0]]) >= base_cfg.c1_lock_thresh:
                continue
            top_i = _best_eligible_idx(idxs, base_cfg.r1_min_d_fwd6_z, r1_eff_expl)
            if top_i is not None and float(val_probs[top_i]) >= r1_t:
                db_thefts += 1
        if db_thefts / n_db > max_db_r1_theft_rate:
            continue
        c3_r1_hits = 0
        for q in c3_qids:
            idxs = q_to_rows[q]
            top_i = _best_eligible_idx(idxs, base_cfg.r1_min_d_fwd6_z, r1_eff_expl)
            if top_i is not None and float(val_probs[top_i]) >= r1_t and bool(val_is_true[top_i]):
                c3_r1_hits += 1
        score = float(c3_r1_hits) - 10.0 * float(db_thefts)
        if score > best_r1_score:
            best_r1_score = score
            best_r1 = r1_t

    best_r2 = min(base_cfg.r2_prob_thresh, best_r1 - 0.05)
    best_r2_score = -1e9
    r2_grid = (0.15, 0.22, 0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.78, 0.85)
    for r2_t in r2_grid:
        if r2_t >= best_r1:
            continue
        c3_r2_hits = 0
        db_r2_entries = 0
        for q in c3_qids:
            idxs = q_to_rows[q]
            top_i = _best_eligible_idx(idxs, base_cfg.r2_min_d_fwd6_z, r2_eff_expl)
            if top_i is not None and float(val_probs[top_i]) >= r2_t and bool(val_is_true[top_i]):
                c3_r2_hits += 1
        for q in db_qids:
            idxs = q_to_rows[q]
            if float(val_c1_prob[idxs[0]]) >= base_cfg.c1_lock_thresh:
                continue
            top_i = _best_eligible_idx(idxs, base_cfg.r2_min_d_fwd6_z, r2_eff_expl)
            if top_i is not None and float(val_probs[top_i]) >= r2_t:
                db_r2_entries += 1
        # Reward C3 Rank-2 rescues while penalizing unnecessary DB-present mid-rank clutter
        score = 0.5 * float(c3_r2_hits) - 0.06 * float(db_r2_entries)
        if score > best_r2_score:
            best_r2_score = score
            best_r2 = r2_t

    d = base_cfg.to_dict()
    d["r1_prob_thresh"] = float(best_r1)
    d["r2_prob_thresh"] = float(best_r2)
    d["tail_prob_thresh"] = float(min(base_cfg.tail_prob_thresh, max(0.05, best_r2 * 0.45)))
    return ChallengerVerifierConfig(**d)


def train_oof_challenger_verifier(
    cand_df: pl.DataFrame,
    incumbent_ctx: Mapping[int, Mapping[str, float]],
    qid_to_fold: Mapping[int, int],
    *,
    truth_key_by_qid: Mapping[int, str],
    db_present_qids: set[int] | frozenset[int],
    n_folds: int = 5,
    cfg: ChallengerVerifierConfig | None = None,
) -> tuple[list[ChallengerVerifierModel], np.ndarray, dict[str, Any]]:
    """Train strictly 5-fold family-grouped OOF challenger verifiers with nested inner-fold calibration.

    - Outer test fold `f` is NEVER touched during weight fitting OR threshold calibration!
    - Inner validation fold `(f + 1) % n_folds` selects thresholds; remaining 3 folds fit weights.
    - Returns `(fold_models, oof_probs, summary)`.
    """
    use_cfg = cfg if cfg is not None else ChallengerVerifierConfig()
    assert_clean_verifier_features(use_cfg.feature_names)

    x_all = build_challenger_feature_matrix(
        cand_df,
        incumbent_ctx,
        feature_names=use_cfg.feature_names,
        fwd6_sd_floor=use_cfg.fwd6_sd_floor,
    )
    qids = cand_df["qid"].cast(pl.Int64).to_numpy()
    mks = [str(k or "") for k in cand_df["metric_key"].cast(pl.String).to_list()]
    folds = np.array([int(qid_to_fold.get(int(q), 0)) for q in qids.tolist()], dtype=np.int32)
    is_db_pres = np.array([int(q) in db_present_qids for q in qids.tolist()], dtype=bool)
    # P1 #2: never force a challenger matching the true key to negative even on C1/C2
    is_true = np.array(
        [(mks[i] != "") and (mks[i] == str(truth_key_by_qid.get(int(qids[i]), ""))) for i in range(len(qids))],
        dtype=bool,
    )
    y_all = is_true.astype(np.float64)
    neg_raw = np.where(is_db_pres, float(use_cfg.db_present_neg_weight), float(use_cfg.c3_neg_weight))
    neg_raw = np.where(is_true, 0.0, neg_raw)

    def _fold_weights(mask: np.ndarray) -> np.ndarray:
        """Compute class-balanced sample weights strictly within `mask` (zero cross-fold leakage!)."""
        m_pos = is_true[mask]
        m_neg_raw = neg_raw[mask]
        n_pos = max(1.0, float(m_pos.sum()))
        n_neg = max(1.0, float(m_neg_raw.sum()))
        pos_scale = float(use_cfg.c3_pos_weight) * (n_neg / n_pos) * 0.25
        return np.where(m_pos, pos_scale, m_neg_raw)

    idx_d_fwd6 = use_cfg.feature_names.index("d_fwd6_lce_vs_m1_z")
    idx_abs_expl = use_cfg.feature_names.index("abs_fwd6_expl_h")
    idx_c1 = use_cfg.feature_names.index("inc_c1_m1_prob")

    fold_models: list[ChallengerVerifierModel] = []
    oof_probs = np.zeros(len(qids), dtype=np.float64)

    for f in range(int(n_folds)):
        inner_val = (f + 1) % int(n_folds)
        m_test = folds == f
        m_inner = folds == inner_val
        m_fit = (~m_test) & (~m_inner)
        if not np.any(m_fit):
            m_fit = ~m_test

        # 1. Fit inner model on 3 folds, calibrate thresholds strictly on inner_val
        inner_model = fit_challenger_verifier_fold(x_all[m_fit], y_all[m_fit], _fold_weights(m_fit), cfg=use_cfg)
        if np.any(m_inner):
            p_inner = inner_model.predict_proba(x_all[m_inner])
            cal_cfg = calibrate_thresholds_nested(
                p_inner,
                x_all[m_inner, idx_d_fwd6],
                x_all[m_inner, idx_abs_expl],
                x_all[m_inner, idx_c1],
                qids[m_inner],
                is_true[m_inner],
                is_db_pres[m_inner],
                base_cfg=use_cfg,
            )
        else:
            cal_cfg = use_cfg

        # 2. Refit weights on all 4 non-test folds with the nested-calibrated config
        m_train4 = ~m_test
        full_fold_model = fit_challenger_verifier_fold(
            x_all[m_train4], y_all[m_train4], _fold_weights(m_train4), cfg=cal_cfg
        )
        fold_models.append(full_fold_model)
        if np.any(m_test):
            oof_probs[m_test] = full_fold_model.predict_proba(x_all[m_test])

    summary = {
        "n_rows": int(len(qids)),
        "n_pos": int(is_true.sum()),
        "n_db_present_neg_rows": int(is_db_pres.sum()),
        "n_c3_neg_rows": int((~is_db_pres & ~is_true).sum()),
        "fold_r1_thresholds": [float(m.cfg.r1_prob_thresh) for m in fold_models],
        "fold_r2_thresholds": [float(m.cfg.r2_prob_thresh) for m in fold_models],
        "mean_weights": {
            name: round(float(np.mean([m.weights[j] for m in fold_models])), 4)
            for j, name in enumerate(use_cfg.feature_names)
        },
        "mean_bias": round(float(np.mean([m.bias for m in fold_models])), 4),
    }
    return fold_models, oof_probs, summary


def predict_ensemble_challenger_proba(
    models: Sequence[ChallengerVerifierModel],
    x: np.ndarray,
) -> tuple[np.ndarray, ChallengerVerifierConfig]:
    """Zero-shot ensemble probability across 5 OOF fold models (for H1, NP500, z_np, SwapGuard)."""
    if not models:
        raise ValueError("models must be non-empty")
    probs = np.mean([m.predict_proba(x) for m in models], axis=0)
    # Median calibrated thresholds across folds
    base = models[0].cfg.to_dict()
    base["r1_prob_thresh"] = float(np.median([m.cfg.r1_prob_thresh for m in models]))
    base["r2_prob_thresh"] = float(np.median([m.cfg.r2_prob_thresh for m in models]))
    return probs, ChallengerVerifierConfig(**base)


# ---------------------------------------------------------------------------
# Calibrated Top-25 Issuance (DB-Rank-1 Protected Challenger Merge)
# ---------------------------------------------------------------------------


def issue_top25_with_challenger_verifier(
    db_df: pl.DataFrame,
    cand_df: pl.DataFrame,
    cand_probs: np.ndarray,
    incumbent_ctx: Mapping[int, Mapping[str, float]],
    *,
    cfg: ChallengerVerifierConfig | None = None,
    rank_col: str = "base_score",
    k: int = 25,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Issue Top-K canonical `metric_key` predictions merging DB incumbents with verified challengers.

    Issuance rules (per query):
      - Empty DB: emit Top-K unique challengers ordered by `cand_probs` (ties broken by `fwd6_lce_bilat`).
      - DB-present:
        1. C1-locked (`inc_c1_m1_prob >= c1_lock_thresh`): challengers NEVER enter Ranks 1..3;
           only tail slots `>= 8` if above `tail_prob_thresh`.
        2. Rank-1 promotion: ONLY if top challenger `h1` passes ALL 3 guards:
           `p_win(h1) >= r1_prob_thresh`, `d_fwd6_lce_vs_m1_z >= r1_min_d_fwd6_z`,
           `abs_fwd6_expl_h >= max(r1_min_abs_expl, swapguard_min_abs_expl)`.
        3. Rank-2..K placement: challengers passing `r2_prob_thresh` & `r2_min_d_fwd6_z` &
           `abs_fwd6_expl_h >= max(r2_min_abs_expl, swapguard_min_abs_expl)` enter immediately
           after DB Rank-1 (strictly protecting DB Rank-1!), up to `max_r2_slots`.
        4. Tail placement: remaining challengers passing `tail_prob_thresh` & `tail_min_d_fwd6_z`
           & `swapguard_min_abs_expl` fill tail slots (up to `max_total_slots_db_present`).
    """
    use_cfg = cfg if cfg is not None else ChallengerVerifierConfig()
    mk_db_col = "metric_key" if "metric_key" in db_df.columns else "key"
    rk_col = rank_col if rank_col in db_df.columns else ("u_member" if "u_member" in db_df.columns else "fwd6_lce_bilat")

    # Group DB incumbents by qid, deduped by metric_key
    db_by_q: dict[int, list[tuple[str, float]]] = {}
    if not db_df.is_empty():
        dedup_db = (
            db_df.select(
                pl.col("qid").cast(pl.Int64),
                pl.col(mk_db_col).cast(pl.String).fill_null("").alias("mk"),
                pl.col(rk_col).cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).alias("sc"),
            )
            .filter(pl.col("mk") != "")
            .group_by(["qid", "mk"])
            .agg(pl.col("sc").max())
            .sort(["qid", "sc", "mk"], descending=[False, True, False])
        )
        for q, mk, sc in dedup_db.iter_rows():
            db_by_q.setdefault(int(q), []).append((str(mk), float(sc)))

    # Group challengers by qid, deduped by metric_key
    cand_by_q: dict[int, list[dict[str, Any]]] = {}
    if not cand_df.is_empty():
        c_qids = cand_df["qid"].cast(pl.Int64).to_list()
        c_mks = [str(m or "") for m in cand_df["metric_key"].cast(pl.String).to_list()]
        c_f6 = (
            cand_df["fwd6_lce_bilat"].cast(pl.Float64).fill_nan(None).to_numpy()
            if "fwd6_lce_bilat" in cand_df.columns
            else np.zeros(cand_df.height, dtype=np.float64)
        )
        c_exp = (
            cand_df["fwd6_explained"].cast(pl.Float64).fill_nan(None).to_numpy()
            if "fwd6_explained" in cand_df.columns
            else np.zeros(cand_df.height, dtype=np.float64)
        )
        best_c: dict[tuple[int, str], dict[str, Any]] = {}
        for i in range(cand_df.height):
            mk = c_mks[i]
            if not mk:
                continue
            # P1 #1: reject non-finite Forward scores so NaN/inf candidates can NEVER be issued!
            if not np.isfinite(c_f6[i]):
                continue
            q = int(c_qids[i])
            p = float(cand_probs[i])
            if not math.isfinite(p):
                continue
            f6_i = float(c_f6[i])
            exp_i = float(np.clip(c_exp[i], 0.0, 1.0)) if np.isfinite(c_exp[i]) else 0.0
            key = (q, mk)
            prev = best_c.get(key)
            if prev is None or (p, f6_i, exp_i) > (prev["prob"], prev["f6"], prev["expl"]):
                best_c[key] = {"mk": mk, "prob": p, "f6": f6_i, "expl": exp_i}
        for (q, _mk), item in best_c.items():
            cand_by_q.setdefault(q, []).append(item)
        for q in cand_by_q:
            cand_by_q[q].sort(key=lambda x: (-x["prob"], -x["f6"], x["mk"]))

    all_qids = sorted(set(db_by_q.keys()) | set(cand_by_q.keys()))
    out_qids: list[int] = []
    out_mks: list[str] = []
    out_ranks: list[int] = []
    out_is_cand: list[bool] = []

    n_r1_promos = 0
    n_r2_entries = 0
    n_tail_entries = 0
    n_queries_with_cand = 0

    for q in all_qids:
        db_list = db_by_q.get(q, [])
        c_list = cand_by_q.get(q, [])
        db_mks = {mk for mk, _ in db_list}
        # Only strictly novel challengers (not already in DB)
        novel = [c for c in c_list if c["mk"] not in db_mks]

        if not db_list:
            # Empty DB: apply SwapGuard absolute-fit floor before emitting Top-K challengers!
            fit_novel = [c for c in novel if c["expl"] >= use_cfg.swapguard_min_abs_expl]
            chosen = fit_novel[: min(k, use_cfg.max_total_slots_empty_db)]
            if chosen:
                n_queries_with_cand += 1
                n_r1_promos += 1
            for rk, item in enumerate(chosen, start=1):
                out_qids.append(q)
                out_mks.append(item["mk"])
                out_ranks.append(rk)
                out_is_cand.append(True)
            continue

        ctx = incumbent_ctx.get(q, {})
        c1_p = float(ctx.get("inc_c1_m1_prob", 0.0))
        f6_m1 = float(ctx.get("f6_m1", 0.0))
        f6_sd = float(max(ctx.get("f6_sd", use_cfg.fwd6_sd_floor), use_cfg.fwd6_sd_floor))
        c1_locked = c1_p >= use_cfg.c1_lock_thresh

        r1_cands: list[dict[str, Any]] = []
        r2_cands: list[dict[str, Any]] = []
        tail_cands: list[dict[str, Any]] = []

        for item in novel:
            d_z = (item["f6"] - f6_m1) / f6_sd
            expl = item["expl"]
            p = item["prob"]
            if expl < use_cfg.swapguard_min_abs_expl:
                continue
            if (
                (not c1_locked)
                and len(r1_cands) == 0
                and p >= use_cfg.r1_prob_thresh
                and d_z >= use_cfg.r1_min_d_fwd6_z
                and expl >= use_cfg.r1_min_abs_expl
            ):
                r1_cands.append(item)
            elif (
                (not c1_locked)
                and len(r2_cands) < use_cfg.max_r2_slots
                and p >= use_cfg.r2_prob_thresh
                and d_z >= use_cfg.r2_min_d_fwd6_z
                and expl >= use_cfg.r2_min_abs_expl
            ):
                r2_cands.append(item)
            elif p >= use_cfg.tail_prob_thresh and d_z >= use_cfg.tail_min_d_fwd6_z:
                tail_cands.append(item)

        # Enforce total DB-present challenger budget
        max_tot = int(use_cfg.max_total_slots_db_present)
        rem = max(0, max_tot - len(r1_cands) - len(r2_cands))
        tail_cands = tail_cands[:rem]

        if r1_cands or r2_cands or tail_cands:
            n_queries_with_cand += 1
            n_r1_promos += len(r1_cands)
            n_r2_entries += len(r2_cands)
            n_tail_entries += len(tail_cands)

        # Assemble final Top-K list:
        #   [r1_cands] + [DB #1] + [r2_cands] + [DB #2..#7] + [tail_cands] + [remaining DB]
        final_rows: list[tuple[str, bool]] = []
        for c in r1_cands:
            final_rows.append((c["mk"], True))
        # Always keep DB #1 at Rank 1 (unless r1_cands promoted) or Rank 2
        final_rows.append((db_list[0][0], False))
        for c in r2_cands:
            final_rows.append((c["mk"], True))
        # Mid DB slots before tail challengers
        mid_db_end = min(len(db_list), 8)
        for mk, _ in db_list[1:mid_db_end]:
            final_rows.append((mk, False))
        for c in tail_cands:
            final_rows.append((c["mk"], True))
        for mk, _ in db_list[mid_db_end:]:
            if len(final_rows) >= k:
                break
            final_rows.append((mk, False))

        # Final canonical dedupe & cap at k
        seen: set[str] = set()
        rk = 0
        for mk, is_c in final_rows:
            if mk in seen:
                continue
            seen.add(mk)
            rk += 1
            out_qids.append(q)
            out_mks.append(mk)
            out_ranks.append(rk)
            out_is_cand.append(is_c)
            if rk >= k:
                break

    issued_df = pl.DataFrame(
        {
            "qid": pl.Series(out_qids, dtype=pl.Int64),
            "metric_key": pl.Series(out_mks, dtype=pl.String),
            "rank": pl.Series(out_ranks, dtype=pl.Int32),
            "is_challenger": pl.Series(out_is_cand, dtype=pl.Boolean),
        }
    )
    telemetry = {
        "n_queries": len(all_qids),
        "n_queries_with_challenger": n_queries_with_cand,
        "n_r1_promotions": n_r1_promos,
        "n_r2_entries": n_r2_entries,
        "n_tail_entries": n_tail_entries,
    }
    return issued_df, telemetry


def issue_top25_oof_by_fold(
    db_df: pl.DataFrame,
    cand_df: pl.DataFrame,
    oof_probs: np.ndarray,
    incumbent_ctx: Mapping[int, Mapping[str, float]],
    fold_models: Sequence[ChallengerVerifierModel],
    qid_to_fold: Mapping[int, int],
    *,
    rank_col: str = "base_score",
    k: int = 25,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Strictly per-outer-fold OOF issuance: each outer fold `f` uses ONLY `fold_models[f].cfg`."""
    all_qids = set()
    if not db_df.is_empty():
        all_qids.update(int(q) for q in db_df["qid"].unique().to_list())
    if not cand_df.is_empty():
        all_qids.update(int(q) for q in cand_df["qid"].unique().to_list())

    n_folds = len(fold_models)
    qids_by_fold: dict[int, set[int]] = {f: set() for f in range(n_folds)}
    for q in all_qids:
        f = int(qid_to_fold.get(q, 0)) % n_folds
        qids_by_fold[f].add(q)

    cand_q_arr = cand_df["qid"].cast(pl.Int64).to_numpy() if not cand_df.is_empty() else np.empty(0, dtype=np.int64)
    parts: list[pl.DataFrame] = []
    agg_tel = {
        "n_queries": 0,
        "n_queries_with_challenger": 0,
        "n_r1_promotions": 0,
        "n_r2_entries": 0,
        "n_tail_entries": 0,
    }
    for f in range(n_folds):
        f_qids = sorted(qids_by_fold[f])
        if not f_qids:
            continue
        f_set = qids_by_fold[f]
        db_f = db_df.filter(pl.col("qid").cast(pl.Int64).is_in(f_qids)) if not db_df.is_empty() else db_df
        if not cand_df.is_empty():
            c_mask = np.isin(cand_q_arr, f_qids)
            cand_f = cand_df.filter(pl.Series(c_mask))
            probs_f = oof_probs[c_mask]
        else:
            cand_f = cand_df
            probs_f = np.empty(0, dtype=np.float64)
        ctx_f = {q: incumbent_ctx[q] for q in f_set if q in incumbent_ctx}
        iss_f, tel_f = issue_top25_with_challenger_verifier(
            db_f, cand_f, probs_f, ctx_f, cfg=fold_models[f].cfg, rank_col=rank_col, k=k
        )
        parts.append(iss_f)
        for tk in agg_tel:
            agg_tel[tk] += int(tel_f[tk])

    if not parts:
        return pl.DataFrame(
            schema={"qid": pl.Int64, "metric_key": pl.String, "rank": pl.Int32, "is_challenger": pl.Boolean}
        ), agg_tel
    return pl.concat(parts, how="vertical").sort(["qid", "rank"]), agg_tel
