"""Issuer v3.1: Unified Exact-Key Finalist Posterior across ALL Routes (Residual MLP + Base4 FitGate).

Replaces v2.3's separate channel-level DB/non-DB normalization and global DB blending with ONE
unified exact-key posterior over canonical finalists `{finalist_1, ..., finalist_M, OUTSIDE_FINALISTS}`:

  1. Canonical `metric_key` deduplication BEFORE feature construction (`0.0 ULP` invariant
     to duplicate rows, row order, and float32/float64 dtype).
  2. Unified canonical finalist slate `F_q` (`<= 20` keys): union of Top-8 DB by `u_phys`,
     Top-8 DB by `u_full`, Top-4 `SA_edit` by `u_nondb_sa`, Top-4 `SA_wri` by `u_nondb_sa`,
     plus any physics-verified C1 key.
  3. Domain-stable `base4_only` candidate-local `FitGateV2Model` (`s1u_v5`, `e2e_v2`,
     `fwd6_expl`, `e2e_v10` — excluding domain-shifting `su31_ll_fwd`), lifting `NP500`
     `fg_eff` from `0.860 (39 zeros)` to `0.917 (23 zeros)` while keeping `sg_perm <= 0.04`
     and `0.0 ULP` algebraic reduction to pure-physics `u_phys` when `fg_eff == 0.0`.
  4. Regularized 2-Layer SiLU Residual MLP (`z_k = x_fin[k] @ w_lin + fg_eff * MLP(x_mlp[k])`)
     initialized from the exact convex sign-constrained linear optimum (`w2 = 0`) and trained
     jointly via L-BFGS-B with exact analytic backpropagation on listwise exact-key
     cross-entropy over `{F_q, OUTSIDE_FINALISTS}` (captures non-linear `sa_arbiter × jdiff ×
     phys_gap × rival_prior` interactions while preserving `v3.0`'s `+0.030` H1 leap!).
  5. Strictly 5-fold family-grouped W1-OOF training (ZERO H1/NP500/H2/NIST/`s2`/`pc_sids`/
     `in_library`, ZERO inner-fold leakage).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.specworld.clean_slim_issuer import (
    _E2E_EQ_SCORE_COLS,
    _VALID_E2E_EQ_MODES,
    DB_ABSENT_FEATURE_NAMES,
    ISODIFF_FINALIST_COLS,
    SA_ARBITER_FEATURE_NAMES,
    CleanSlimFeatures,
    CleanSlimFoldModel,
    CleanSlimIssuerConfig,
    CleanSlimStackIssuer,
    FitGateV2Model,
    RegularizedLogisticModel,
    _align_feature_matrix,
    _apply_e2e_eq,
    _apply_fwd6v2_substitution,
    _cap_below_monotonic,
    _compute_sg_phys_anchors,
    _dedup_by_key_max,
    _dedup_log_softmax_1d,
    _log_softmax_1d,
    _sigmoid,
    attach_extra_physics_parquets,
    attach_isodiff_parquets,
    build_query_arbiter_features,
    extract_clean_slim_features,
    fit_regularized_logistic,
    flat_top_deadband,
    train_clean_slim_fold,
    verify_e2e_eq_parquet_paths,
)


def oof_cache_fingerprint(
    qids: np.ndarray,
    metric_keys: Sequence[str],
    row_folds: np.ndarray,
    extra_physics_dir: Path | str | None,
    *,
    smiles: Sequence[str] | None = None,
    feature_arrays: Sequence[np.ndarray] = (),
    extra_physics_parquets: Sequence[Path | str] = (),
    e2e_eq_dir: Path | str | None = None,
    e2e_eq_mode: str = "none",
    e2e_eq_parquets: Sequence[Path | str] = (),
    isodiff_dir: Path | str | None = None,
    isodiff_parquets: Sequence[Path | str] = (),
    owner_labels: Sequence[tuple[int, str, str, str]] = (),
    config_payload: Mapping[str, Any] | None = None,
    seed: int | None = None,
    precomputed_base_model_dir: Path | str | None = None,
    cache_path: Path | str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of row identities, SMILES, feature arrays, fold split, W1 labels/metadata, config, base-model mode, and physics/e2e_eq parquet digests."""
    if e2e_eq_mode not in _VALID_E2E_EQ_MODES:
        raise ValueError(
            f"[oof_cache_fingerprint] Invalid e2e_eq_mode={e2e_eq_mode!r}; expected {sorted(_VALID_E2E_EQ_MODES)}"
        )
    h = hashlib.sha256()
    h.update(f"extra_physics_dir={str(extra_physics_dir) if extra_physics_dir is not None else ''}\n".encode())
    h.update(f"e2e_eq_mode={e2e_eq_mode}\n".encode())
    h.update(f"e2e_eq_dir={str(Path(e2e_eq_dir).resolve()) if e2e_eq_dir is not None else ''}\n".encode())
    h.update(f"isodiff_dir={str(Path(isodiff_dir).resolve()) if isodiff_dir is not None else ''}\n".encode())
    h.update(f"seed={seed}\n".encode())
    if precomputed_base_model_dir is None:
        h.update(b"base_model_mode=fresh\n")
    else:
        bdir = Path(precomputed_base_model_dir).resolve()
        skip_cache = Path(cache_path).resolve() if cache_path is not None else None
        h.update(f"base_model_mode=precomputed:{bdir}\n".encode())
        if bdir.is_dir():
            for fp_child in sorted(p for p in bdir.rglob("*") if p.is_file()):
                if (skip_cache is not None and fp_child.resolve() == skip_cache) or fp_child.name.startswith(
                    "base_oof_cache"
                ):
                    continue
                rel = fp_child.relative_to(bdir).as_posix()
                ch = hashlib.sha256(fp_child.read_bytes()).hexdigest()
                h.update(f"base_file:{rel}:{ch}\n".encode())
    if config_payload is not None:
        h.update(f"cfg={json.dumps(config_payload, sort_keys=True)}\n".encode())
    for p_raw in extra_physics_parquets:
        p = Path(p_raw)
        if p.is_file():
            fh = hashlib.sha256(p.read_bytes()).hexdigest()
            h.update(f"parquet:{p.name}:{fh}\n".encode())
    for p_res in sorted((Path(p).resolve() for p in e2e_eq_parquets), key=lambda p: str(p)):
        if not p_res.is_file():
            raise FileNotFoundError(f"[oof_cache_fingerprint] Missing verified e2e_eq parquet: {p_res}")
        fh = hashlib.sha256(p_res.read_bytes()).hexdigest()
        h.update(f"e2e_eq_parquet:{p_res.name}:{fh}\n".encode())
    for p_res in sorted((Path(p).resolve() for p in isodiff_parquets), key=lambda p: str(p)):
        if not p_res.is_file():
            raise FileNotFoundError(f"[oof_cache_fingerprint] Missing isodiff parquet: {p_res}")
        fh = hashlib.sha256(p_res.read_bytes()).hexdigest()
        h.update(f"isodiff_parquet:{p_res.name}:{fh}\n".encode())
    for qid, tk, cls, pool in sorted(owner_labels):
        h.update(f"owner:{int(qid)}\t{tk}\t{cls}\t{pool}\n".encode())
    h.update(f"n={len(qids)}\n".encode())
    smis = smiles if smiles is not None else [""] * len(qids)
    for q, mk, smi, f in zip(qids.tolist(), metric_keys, smis, row_folds.tolist(), strict=True):
        h.update(f"{int(q)}\t{mk}\t{smi}\t{int(f)}\n".encode())
    for arr in feature_arrays:
        c = np.ascontiguousarray(arr)
        h.update(f"arr:{c.shape}:{c.dtype.str}\n".encode())
        h.update(c.tobytes())
    return h.hexdigest()


def save_base_oof_cache(
    cache_path: Path,
    oof_dict: dict[str, np.ndarray],
    fingerprint: str,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, fingerprint=np.array(fingerprint), **oof_dict)


def load_base_oof_cache(
    cache_path: Path,
    expected_fingerprint: str,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load cached 5-fold inner OOF predictions, failing closed on missing or mismatched fingerprint."""
    with np.load(cache_path) as z:
        if "fingerprint" not in z.files:
            raise ValueError(f"[base_oof_cache] Missing required provenance fingerprint in {cache_path}")
        actual = str(z["fingerprint"].item())
        if actual != expected_fingerprint:
            raise ValueError(
                f"[base_oof_cache] Provenance mismatch in {cache_path}: "
                f"expected {expected_fingerprint[:16]}..., got {actual[:16]}..."
            )
        return {f: (z[f"p{f}"].copy(), z[f"f{f}"].copy(), z[f"n{f}"].copy()) for f in range(5)}


# ---------------------------------------------------------------------------
# Feature Schema & Physical Monotonicity Bounds
# ---------------------------------------------------------------------------

BASE4_FIT_SENSORS: frozenset[str] = frozenset({"s1u_v5", "e2e_v2", "fwd6_expl", "e2e_v10"})
EXACT_KEY_SCHEMA_VERSION: str = "v3.4_r4"

# The 5 orthogonal physics engines used for cross-engine DB consensus & non-DB agreement
FIVE_PHYSICS_ENGINES: tuple[tuple[str, float], ...] = (
    ("fwd6_lce", 1.5),
    ("e2e_v10", 1.0),
    ("e2e_v2", 1.0),
    ("su31_score", 1.0),
    ("sdelta_score", 1.0),
)

C1_JOINT_FEATURE_NAMES: tuple[str, ...] = (
    "c1_logit_p",
    "c1_prob_gap_best",
    "c1_marg_logit",
    "c1_pair_logit",
    "c1_log_nmatch",
    "c1_compat_mean",
    "c1_phys_gap",
    "c1_is_top_phys",
    "c1_eng_r1_frac",
    "c1_eng_mean_z",
)

EXTRA_SENSOR_SPECS: tuple[tuple[str, float], ...] = (
    ("su31_score", 1.5),
    ("su31_ll_fwd", 1.5),
    ("su31_r_cross", 1.5),
    ("su31_s_duel", 1.5),
    ("sdelta_score", 1.5),
)

CORE_SENSOR_SPECS: tuple[tuple[str, float], ...] = (
    ("fwd6_lce", 2.0),
    ("fwd6_expl", 0.20),
    ("e2e_v10", 1.5),
    ("e2e_v2", 1.5),
    ("s1u_v5", 1.5),
    ("fh_logp", 1.5),
)

# Linear base feature specs: (name, lower_bound, upper_bound) in natural physical units
FIN_FEATURE_SPECS: tuple[tuple[str, float | None, float | None], ...] = (
    # Group A: Zero-anchored DB physics, physics-gated prior trust, 5-engine per-engine DB gaps,
    # & continuous inner-OOF calibrated C1xPhysics log-odds evidence.
    # (ALL DB gap features are 0.0 at each score's #1 DB finalist, <= 0.0 for weaker DB rivals,
    # 0.0 on non-DB; 100% decoupled from `0 < fg_eff <= 1.0`!)
    ("db_rival_sig_gap", 0.50, 3.00),
    ("db_rival_exp_gap", 0.0, 2.00),
    ("db_phys_gap", 0.25, 3.00),
    ("db_eng_r1_gap", 0.0, 2.50),
    ("db_fwd6_gap", 0.0, 1.50),
    ("db_e2e10_gap", 0.0, 1.50),
    ("db_e2e2_gap", 0.0, 1.50),
    ("db_su33_gap", 0.0, 1.50),
    ("db_su33_duel_gap", 0.0, 2.50),
    ("db_sdelta_gap", 0.0, 1.50),
    ("db_isodiff_gap", 0.0, 2.50),
    ("db_isodiff_score_gap", 0.0, 2.00),
    ("db_c1_joint_ev", 0.0, 6.00),
    ("db_c1_cal_prob", 0.0, 6.00),
    ("is_multi_db_nd", 0.0, 1.50),
    # Group B: Shared equal-evidence per-sensor pure-physics leads (100% present on DB, SA_edit, SA_wri)
    ("abs_fit_j_gap_top", 0.0, 1.00),
    ("fwd6_lce_lead_db", 0.0, 1.00),
    ("fwd6_expl_lead_db", 0.0, 1.00),
    ("e2e_v10_lead_db", 0.0, 1.00),
    ("e2e_v2_lead_db", 0.0, 1.00),
    ("s1u_v5_lead_db", 0.0, 1.00),
    ("fh_logp_lead_db", 0.0, 1.00),
    ("su31_score_lead_db", 0.0, 1.00),
    ("su31_ll_fwd_lead_db", 0.0, 1.00),
    ("su31_r_cross_lead_db", 0.0, 1.00),
    ("su31_s_duel_lead_db", 0.0, 1.00),
    ("sdelta_score_lead_db", 0.0, 1.00),
    ("isodiff_delta_lead_db", 0.0, 1.50),
    ("isodiff_score_lead_db", 0.0, 1.50),
    # Group C: Non-DB equal-evidence challenger terms (0.0 on DB; scaled by fg_eff;
    # ZERO prior-leaking `p_absent_db` so OOD low-prior DB queries like H1 are never penalized!)
    ("is_edit_sa", None, 0.0),
    ("is_wri_sa", None, 0.0),
    ("nd_within_gap", 0.50, 3.00),
    ("edit_nd_lead", 0.0, 2.00),
    ("wri_nd_lead", 0.0, 2.00),
    ("edit_phys_lead", 0.0, 2.00),
    ("wri_phys_lead", 0.0, 2.00),
    ("nd_both_deficit", 1.00, 4.00),
    ("nd_sa_arbiter_logit", 0.0, 2.00),
    ("nd_eng_win_frac", 0.0, 2.50),
)

FIN_FEATURE_NAMES: tuple[str, ...] = tuple(s[0] for s in FIN_FEATURE_SPECS)

# Compact non-linear interaction input for the 2-layer SiLU Residual MLP (zero prior-leaking p_absent_db!)
MLP_FEATURE_NAMES: tuple[str, ...] = (
    "is_db_f",
    "is_edit_f",
    "is_wri_f",
    "db_rival_sig_gap",
    "db_rival_exp_gap",
    "db_phys_gap",
    "db_eng_r1_frac",
    "db_fwd6_gap",
    "db_e2e10_gap",
    "db_e2e2_gap",
    "db_su33_gap",
    "db_su33_duel_gap",
    "db_sdelta_gap",
    "db_isodiff_gap",
    "db_isodiff_score_gap",
    "isodiff_gate_q",
    "eng_agree_q",
    "best_fwd6_expl_q",
    "log_n_scans_q",
    "db_c1_joint_ev",
    "db_c1_cal_prob",
    "is_db_top_phys",
    "is_db_top_full",
    "u_phys_top1_margin",
    "top_full_phys_gap",
    "nd_within_gap",
    "phys_gap_db",
    "nd_gap_db",
    "phys_margin_2nd",
    "nd_margin_2nd",
    "abs_fit_j",
    "sa_arbiter_logit_q",
    "fwd6_lce_lead_db",
    "e2e_v10_lead_db",
    "su31_score_lead_db",
    "su31_s_duel_lead_db",
    "sdelta_score_lead_db",
    "isodiff_delta_lead_db",
    "isodiff_score_lead_db",
    "nd_eng_win_frac",
)

OUT_FEATURE_NAMES: tuple[str, ...] = (
    "max_abs_fit_j",
    "max_db_abs_fit_j",
    "max_nd_abs_fit_j",
    "fg_eff_q",
    "p_absent_db",
    "top1_minus_top2_phys",
    "top1_minus_top2_nd",
    "has_db",
    "has_nondb",
    "log_n_fin",
    "best_fwd6_expl",
    "best_s1u_v5",
    "best_su31_score",
)


@dataclass
class ExactKeyIssuerConfig:
    """Configuration for Issuer v3.2 Unified Exact-Key Finalist Posterior (Rival-Specific Prior Trust)."""

    base_cfg: CleanSlimIssuerConfig
    k_db_phys: int = 8
    k_db_full: int = 8
    k_edit_sa: int = 4
    k_wri_sa: int = 4
    beta_db_phys: float = 0.75
    prior_exp_alpha: float = 1.00
    prior_sig_beta: float = 3.00
    prior_sig_tau: float = 1.40
    prior_phys_scale: float = 2.50
    apply_query_prior_trust: bool = True
    r1_nd_phys_floor: float = -0.15
    r1_nd_jdiff_floor: float = 0.80
    fg_sharp_knee: float = 1.00
    use_base4_fit_gate: bool = True
    fg_ctrl_q_lo: float = 0.90
    mlp_hidden: int = 32
    l2_fin: float = 6.0
    l2_mlp: float = 80.0
    l2_out: float = 6.0
    db_cls_upweight: float = 3.0
    np_upweight: float = 2.5
    disagree_upweight: float = 1.5
    prior_fg_power: float = 1.0
    e2e_eq_mode: str = "none"
    c1_soft_floor: float = 0.15
    c1_pair_floor: float = -1.80
    c1_ev_offset: float = 0.0
    c1_joint_l2: float = 0.02
    use_continuous_c1: bool = True
    use_isodiff_finalist: bool = True
    require_isodiff_provenance: bool = False
    oof_it_phys: int = 100
    oof_it_full: int = 270
    oof_it_nd: int = 220

    def __post_init__(self) -> None:
        if self.e2e_eq_mode not in _VALID_E2E_EQ_MODES:
            raise ValueError(
                f"[ExactKeyIssuerConfig] Invalid e2e_eq_mode={self.e2e_eq_mode!r}; expected {sorted(_VALID_E2E_EQ_MODES)}"
            )
        if self.base_cfg.e2e_eq_mode not in _VALID_E2E_EQ_MODES:
            raise ValueError(
                f"[ExactKeyIssuerConfig] Invalid base_cfg.e2e_eq_mode={self.base_cfg.e2e_eq_mode!r}; "
                f"expected {sorted(_VALID_E2E_EQ_MODES)}"
            )
        if self.e2e_eq_mode == "none" and self.base_cfg.e2e_eq_mode != "none":
            self.e2e_eq_mode = self.base_cfg.e2e_eq_mode
        elif self.e2e_eq_mode != "none" and self.base_cfg.e2e_eq_mode == "none":
            self.base_cfg = replace(self.base_cfg, e2e_eq_mode=self.e2e_eq_mode)
        elif self.e2e_eq_mode != self.base_cfg.e2e_eq_mode:
            raise ValueError(
                f"[ExactKeyIssuerConfig] Conflicting e2e_eq_mode={self.e2e_eq_mode!r} vs "
                f"base_cfg.e2e_eq_mode={self.base_cfg.e2e_eq_mode!r}!"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["base_cfg"] = self.base_cfg.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ExactKeyIssuerConfig:
        dd = dict(d)
        dd["base_cfg"] = CleanSlimIssuerConfig.from_dict(dd["base_cfg"])
        return cls(**dd)


# ---------------------------------------------------------------------------
# Base4 Candidate-Local FitGate Helper (Zero Domain-Shifting su31_ll_fwd!)
# ---------------------------------------------------------------------------


def _fit_base4_fit_gate(
    feats: CleanSlimFeatures,
    row_db_tr_mask: np.ndarray,
    q_tr_mask: np.ndarray,
    row_decoy_tr_mask: np.ndarray,
    cfg: CleanSlimIssuerConfig,
    seed: int,
    *,
    ctrl_q_lo: float = 0.925,
) -> FitGateV2Model:
    """Fit `FitGateV2Model` strictly on domain-stable `base4` sensors (`s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`)."""
    orig_sensors = feats.fit_sensor_raws
    try:
        feats.fit_sensor_raws = {k: v for k, v in orig_sensors.items() if k in BASE4_FIT_SENSORS}
        return FitGateV2Model.fit_on_w1(
            feats,
            row_db_tr_mask,
            q_tr_mask,
            row_decoy_tr_mask=row_decoy_tr_mask,
            q_lo=cfg.fg_q_lo,
            q_hi=cfg.fg_q_hi,
            ctrl_q_lo=float(ctrl_q_lo),
            ctrl_q_hi=max(cfg.fg_ctrl_q_hi, 0.992),
            ctrl_shift=cfg.fg_ctrl_shift,
            ctrl_min_width=cfg.fg_ctrl_min_width,
            seed=seed,
        )
    finally:
        feats.fit_sensor_raws = orig_sensors


def _predict_ensemble_fit_gate(
    feats: CleanSlimFeatures,
    fit_gate_models: Sequence[FitGateV2Model],
) -> tuple[np.ndarray, np.ndarray]:
    nq = len(feats.unique_qids)
    if nq == 0 or not fit_gate_models:
        return np.zeros(nq, dtype=np.float64), np.ones(nq, dtype=np.float64)
    fg_raw = np.zeros(nq, dtype=np.float64)
    inv_m = 1.0 / float(len(fit_gate_models))
    for fgm in fit_gate_models:
        j_f, _ = fgm.predict_fg_eff(feats)
        fg_raw += j_f * inv_m
    mean_lo = float(np.mean([fgm.deadband_lo for fgm in fit_gate_models]))
    mean_hi = float(np.mean([fgm.deadband_hi for fgm in fit_gate_models]))
    fg_eff = flat_top_deadband(fg_raw, lo=mean_lo, hi=mean_hi)
    return fg_raw, fg_eff


# ---------------------------------------------------------------------------
# Canonical Exact-Key Finalist Slate & Feature Builder
# ---------------------------------------------------------------------------


@dataclass
class QueryFinalistSlate:
    """Canonical deduplicated finalist slate for one query."""

    qid: int
    keys: list[str]
    x_fin: np.ndarray  # (M, D_fin) float64
    x_mlp: np.ndarray  # (M, D_mlp) float64
    x_out: np.ndarray  # (D_out,) float64
    is_db_fin: np.ndarray  # (M,) bool
    phys_gap_db_fin: np.ndarray  # (M,) float64
    nd_gap_db_fin: np.ndarray  # (M,) float64
    has_disagree: bool
    fg_eff: float
    c1_joint_prob_fin: np.ndarray | None = None  # (M,) float64
    c1_active_fin: np.ndarray | None = None  # (M,) bool
    c1_x_fin: np.ndarray | None = None  # (M, D_c1) float64


def _row_abs_fit_j(feats: CleanSlimFeatures, fit_gate_models: Sequence[Any]) -> np.ndarray:
    """Compute candidate-local absolute spectral fit `j(r)` averaged across fold FitGateV2 models."""
    n = len(feats.qids)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    v2_models = [m for m in fit_gate_models if isinstance(m, FitGateV2Model)]
    if not v2_models:
        return np.zeros(n, dtype=np.float64)
    j_acc = np.zeros(n, dtype=np.float64)
    inv_m = 1.0 / float(len(v2_models))
    for fgm in v2_models:
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)
        for sname, sw, sfl, m50, sc in zip(
            fgm.sensor_names, fgm.sensor_weights, fgm.sensor_floors, fgm.q50, fgm.scale, strict=True
        ):
            arr = feats.fit_sensor_raws.get(sname)
            if arr is None:
                continue
            fin = np.isfinite(arr)
            z = np.where(fin, np.clip((arr - float(m50)) / max(float(sc), 1e-3), float(sfl), 2.5), 0.0)
            num += np.where(fin, float(sw) * z, 0.0)
            den += np.where(fin, float(sw), 0.0)
        j_f = np.where(den >= 0.45, num / np.maximum(den, 1e-8), -2.0)
        j_acc += j_f * inv_m
    return j_acc


def _resolve_extra_sensor(fit_sensor_raws: Mapping[str, np.ndarray], sname: str) -> np.ndarray | None:
    """Resolve extra physics sensor, supporting `plug_` prefix and su36_ -> su3435_ -> su35p1_ -> su35_ -> su34_ -> su33_ -> su32_ -> su31_."""
    if sname.startswith("su31_"):
        suffix = sname[len("su31_") :]
        for pref in ("su36_", "su3435_", "su35p1_", "su35_", "su34_", "su33_", "su32_", "su31_"):
            for key in (f"plug_{pref}{suffix}", f"{pref}{suffix}"):
                arr = fit_sensor_raws.get(key)
                if arr is not None:
                    return arr
        return None
    for key in (f"plug_{sname}", sname):
        arr = fit_sensor_raws.get(key)
        if arr is not None:
            return arr
    return None


def _sensor_raw_arrays(feats: CleanSlimFeatures) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "fwd6_lce": feats.raw_fwd6_lce,
        "fwd6_expl": feats.raw_fwd6_expl,
        "e2e_v10": feats.raw_e2e10,
        "e2e_v2": feats.raw_e2e2,
        "s1u_v5": feats.raw_s1u,
        "fh_logp": feats.fh_logp_rel,
    }
    for sname, _ in EXTRA_SENSOR_SPECS:
        arr = _resolve_extra_sensor(feats.fit_sensor_raws, sname)
        if arr is not None:
            out[sname] = arr
    return out


def _sa_arbiter_logits(
    feats: CleanSlimFeatures,
    u_phys: np.ndarray,
    u_full: np.ndarray,
    u_nd: np.ndarray,
    fold_models: Sequence[CleanSlimFoldModel],
) -> np.ndarray:
    """Return raw ensemble Stage-A arbiter logits (without v2.3's `sa_logit_shift`, matching inner calibration)."""
    nq = len(feats.unique_qids)
    if nq == 0 or not fold_models:
        return np.zeros(nq, dtype=np.float64)
    _, x_sa = build_query_arbiter_features(feats, u_phys, u_full, u_nd)
    acc = np.zeros(nq, dtype=np.float64)
    inv_m = 1.0 / float(len(fold_models))
    for fm in fold_models:
        if hasattr(fm.sa_arbiter_model, "predict_logit"):
            x_use = _align_feature_matrix(
                x_sa, SA_ARBITER_FEATURE_NAMES, fm.sa_arbiter_model.feature_names, context=f"fold{fm.fold}.sa_arbiter"
            )
            acc += fm.sa_arbiter_model.predict_logit(x_use) * inv_m
        else:
            raw = np.asarray(fm.sa_arbiter_model.predict(x_sa.astype(np.float32), raw_score=True), dtype=np.float64)
            acc += raw * inv_m
    return acc


def _score_c1_joint_models(
    x_c1: np.ndarray,
    c1_active: np.ndarray,
    c1_joint_models: Sequence[RegularizedLogisticModel] | None,
    *,
    allow_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(c1_joint_logit, c1_joint_prob)` over finalists (log-space ensemble average)."""
    m = len(c1_active)
    logits = np.full(m, -10.0, dtype=np.float64)
    probs = np.zeros(m, dtype=np.float64)
    if m == 0 or not bool(c1_active.any()):
        return logits, probs
    xa = x_c1[c1_active]
    valid_models = [mdl for mdl in (c1_joint_models or ()) if mdl is not None]
    if valid_models:
        acc = np.zeros(len(xa), dtype=np.float64)
        inv_m = 1.0 / float(len(valid_models))
        for mdl in valid_models:
            acc += mdl.predict_logit(xa) * inv_m
        lg_a = np.clip(acc, -10.0, 10.0)
    elif allow_fallback:
        # Deterministic monotonic fallback when no C1JointModel is fit (e.g. tiny synthetic fixtures)
        # x_c1 cols: 0=c1_logit_p, 6=c1_phys_gap
        lg_a = np.clip(xa[:, 0] - 0.65 * xa[:, 6], -10.0, 10.0)
    else:
        return logits, probs
    logits[c1_active] = lg_a
    probs[c1_active] = _sigmoid(lg_a)
    return logits, probs


def fit_c1_joint_model(
    slates: Sequence[QueryFinalistSlate],
    q_to_truth: Mapping[int, str],
    *,
    l2: float = 2.0,
) -> RegularizedLogisticModel | None:
    """Fit L2-regularized continuous C1xPhysics joint log-odds model strictly on training slates."""
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for sl in slates:
        if not sl.keys or sl.c1_active_fin is None or sl.c1_x_fin is None:
            continue
        if not bool(sl.c1_active_fin.any()):
            continue
        tk = q_to_truth.get(sl.qid, "")
        if not tk:
            continue
        for i in np.flatnonzero(sl.c1_active_fin).tolist():
            xs.append(sl.c1_x_fin[i])
            ys.append(1.0 if sl.keys[i] == tk else 0.0)
    if len(ys) < 10:
        return None
    y_arr = np.asarray(ys, dtype=np.float64)
    n_pos = float(y_arr.sum())
    if n_pos < 2.0 or (len(y_arr) - n_pos) < 2.0:
        return None
    x_arr = np.vstack(xs).astype(np.float64)
    return fit_regularized_logistic(x_arr, y_arr, C1_JOINT_FEATURE_NAMES, l2=float(l2))


def build_query_finalist_slates(
    feats: CleanSlimFeatures,
    u_phys: np.ndarray,
    u_full: np.ndarray,
    u_nd: np.ndarray,
    j_row: np.ndarray,
    fg_eff: np.ndarray,
    p_absent_db: np.ndarray,
    sa_arb_logit: np.ndarray,
    cfg: ExactKeyIssuerConfig,
    *,
    u_phys_c1_safe: np.ndarray | None = None,
    c1_joint_models: Sequence[RegularizedLogisticModel] | None = None,
    c1_models_by_qid: Mapping[int, Sequence[RegularizedLogisticModel]] | None = None,
) -> list[QueryFinalistSlate]:
    """Build deterministic canonical deduplicated finalist slates for all queries in `feats`.

    100% invariant (0.0 ULP) to duplicate rows, row order, and float32/float64 dtype.
    """
    sensors = _sensor_raw_arrays(feats)
    all_sensor_specs = CORE_SENSOR_SPECS + EXTRA_SENSOR_SPECS
    u_phys_c1 = u_phys_c1_safe if u_phys_c1_safe is not None else u_phys
    base_cfg = cfg.base_cfg
    n_rows = len(feats.qids)
    c1_nmatch_arr = feats.c1_n_matched if feats.c1_n_matched is not None else np.where(feats.c1_verified_hi | feats.c1_verified_t2, float(base_cfg.c1_min_peaks), 0.0)
    c1_marg_arr = feats.c1_marg_logit if feats.c1_marg_logit is not None else np.full(n_rows, np.nan, dtype=np.float64)
    c1_pair_arr = feats.c1_max_pair_logit if feats.c1_max_pair_logit is not None else np.full(n_rows, np.nan, dtype=np.float64)
    c1_pol_arr = feats.c1_compat_pol if feats.c1_compat_pol is not None else np.zeros(n_rows, dtype=np.float64)
    c1_add_arr = feats.c1_compat_add if feats.c1_compat_add is not None else np.zeros(n_rows, dtype=np.float64)
    c1_ce_arr = feats.c1_compat_ce if feats.c1_compat_ce is not None else np.zeros(n_rows, dtype=np.float64)
    n_scans_arr = feats.n_scans if feats.n_scans is not None else np.ones(n_rows, dtype=np.float64)
    iso_delta_arr = feats.isodiff_delta if feats.isodiff_delta is not None else np.full(n_rows, np.nan, dtype=np.float64)
    iso_gate_arr = feats.isodiff_gate if feats.isodiff_gate is not None else np.zeros(n_rows, dtype=np.float64)
    iso_score_arr = feats.isodiff_score if feats.isodiff_score is not None else np.full(n_rows, np.nan, dtype=np.float64)

    slates: list[QueryFinalistSlate] = []
    for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
        qid = int(feats.unique_qids[qi])
        idx = feats.q_order[b:e]
        fge_q = float(fg_eff[qi])
        fge_scale = (fge_q ** float(cfg.prior_fg_power)) if fge_q > 0.0 else 0.0
        p_ab_q = float(np.clip(p_absent_db[qi], 1e-4, 0.995))
        sa_logit_q = float(np.clip(sa_arb_logit[qi], -4.0, 4.0))
        n_scans_q = float(np.max(n_scans_arr[idx])) if len(idx) > 0 else 1.0
        log_n_scans_q = math.log1p(max(n_scans_q, 1.0))

        sa_mask = feats.is_db[idx] | feats.is_stagea[idx]
        sa_idx = idx[sa_mask]
        if len(sa_idx) == 0:
            slates.append(
                QueryFinalistSlate(
                    qid=qid,
                    keys=[],
                    x_fin=np.zeros((0, len(FIN_FEATURE_NAMES)), dtype=np.float64),
                    x_mlp=np.zeros((0, len(MLP_FEATURE_NAMES)), dtype=np.float64),
                    x_out=np.zeros(len(OUT_FEATURE_NAMES), dtype=np.float64),
                    is_db_fin=np.zeros(0, dtype=np.bool_),
                    phys_gap_db_fin=np.zeros(0, dtype=np.float64),
                    nd_gap_db_fin=np.zeros(0, dtype=np.float64),
                    has_disagree=False,
                    fg_eff=fge_q,
                    c1_joint_prob_fin=np.zeros(0, dtype=np.float64),
                    c1_active_fin=np.zeros(0, dtype=np.bool_),
                    c1_x_fin=np.zeros((0, len(C1_JOINT_FEATURE_NAMES)), dtype=np.float64),
                )
            )
            continue

        is_db_sa = feats.is_db[sa_idx]
        best_db_c1_p = float(np.max(u_phys_c1[sa_idx[is_db_sa]])) if bool(is_db_sa.any()) else -1e9

        # Step 1: Canonical metric_key deduplication BEFORE finalist selection & features
        by_key: dict[str, dict[str, Any]] = {}
        for r in sa_idx:
            ri = int(r)
            mk = feats.metric_keys[ri]
            if not mk:
                continue
            r_db = bool(feats.is_db[ri])
            r_wri = (not r_db) and bool(feats.is_wri_sa[ri])
            r_edit = (not r_db) and (not r_wri)
            up = float(u_phys[ri])
            up_c1 = float(u_phys_c1[ri])
            uf = float(u_full[ri]) if r_db else -1e9
            un = float(u_nd[ri])
            jr = float(j_row[ri])
            c1_p = float(feats.c1_prob_raw[ri]) if r_db else 0.0
            c1_nm = float(c1_nmatch_arr[ri]) if r_db else 0.0
            c1_mg = float(c1_marg_arr[ri]) if (r_db and np.isfinite(c1_marg_arr[ri])) else float("nan")
            c1_pr = float(c1_pair_arr[ri]) if (r_db and np.isfinite(c1_pair_arr[ri])) else float("nan")
            c1_cm = float((c1_pol_arr[ri] + c1_add_arr[ri] + c1_ce_arr[ri]) / 3.0) if r_db else 0.0
            iso_g = float(iso_gate_arr[ri]) if (np.isfinite(iso_gate_arr[ri]) and iso_gate_arr[ri] > 0.0 and np.isfinite(iso_delta_arr[ri])) else 0.0
            iso_d = float(iso_delta_arr[ri]) if iso_g > 0.0 else float("nan")
            iso_s = float(iso_score_arr[ri]) if (iso_g > 0.0 and np.isfinite(iso_score_arr[ri])) else float("nan")

            rec = by_key.get(mk)
            if rec is None:
                s_vals: dict[str, float] = {}
                for sname, _ in all_sensor_specs:
                    sarr = sensors.get(sname)
                    s_vals[sname] = float(sarr[ri]) if (sarr is not None and np.isfinite(sarr[ri])) else float("nan")
                by_key[mk] = {
                    "is_db": r_db,
                    "is_edit": r_edit,
                    "is_wri": r_wri,
                    "u_phys": up,
                    "u_phys_c1": up_c1 if r_db else -1e9,
                    "u_full": uf,
                    "u_nd": un,
                    "j": jr,
                    "c1_prob": c1_p,
                    "c1_nm": c1_nm,
                    "c1_marg": c1_mg,
                    "c1_pair": c1_pr,
                    "c1_compat": c1_cm,
                    "iso_gate": iso_g,
                    "iso_delta": iso_d,
                    "iso_score": iso_s,
                    "sensors": s_vals,
                }
            else:
                rec["is_db"] = rec["is_db"] or r_db
                rec["is_edit"] = rec["is_edit"] or r_edit
                rec["is_wri"] = rec["is_wri"] or r_wri
                if up > rec["u_phys"]:
                    rec["u_phys"] = up
                if r_db and up_c1 > rec["u_phys_c1"]:
                    rec["u_phys_c1"] = up_c1
                if r_db and uf > rec["u_full"]:
                    rec["u_full"] = uf
                if un > rec["u_nd"]:
                    rec["u_nd"] = un
                if jr > rec["j"]:
                    rec["j"] = jr
                if iso_g > 0.0:
                    if iso_g > rec["iso_gate"]:
                        rec["iso_gate"] = iso_g
                    if math.isfinite(iso_d) and (not math.isfinite(rec["iso_delta"]) or iso_d > rec["iso_delta"]):
                        rec["iso_delta"] = iso_d
                    if math.isfinite(iso_s) and (not math.isfinite(rec["iso_score"]) or iso_s > rec["iso_score"]):
                        rec["iso_score"] = iso_s
                if r_db:
                    if c1_p > rec["c1_prob"]:
                        rec["c1_prob"] = c1_p
                    if c1_nm > rec["c1_nm"]:
                        rec["c1_nm"] = c1_nm
                    if math.isfinite(c1_mg) and (not math.isfinite(rec["c1_marg"]) or c1_mg > rec["c1_marg"]):
                        rec["c1_marg"] = c1_mg
                    if math.isfinite(c1_pr) and (not math.isfinite(rec["c1_pair"]) or c1_pr > rec["c1_pair"]):
                        rec["c1_pair"] = c1_pr
                    if c1_cm > rec["c1_compat"]:
                        rec["c1_compat"] = c1_cm
                sv_map = rec["sensors"]
                for sname, _ in all_sensor_specs:
                    sarr = sensors.get(sname)
                    if sarr is not None and np.isfinite(sarr[ri]):
                        sv = float(sarr[ri])
                        prev_s = sv_map[sname]
                        if not math.isfinite(prev_s) or sv > prev_s:
                            sv_map[sname] = sv

        if not by_key:
            slates.append(
                QueryFinalistSlate(
                    qid=qid,
                    keys=[],
                    x_fin=np.zeros((0, len(FIN_FEATURE_NAMES)), dtype=np.float64),
                    x_mlp=np.zeros((0, len(MLP_FEATURE_NAMES)), dtype=np.float64),
                    x_out=np.zeros(len(OUT_FEATURE_NAMES), dtype=np.float64),
                    is_db_fin=np.zeros(0, dtype=np.bool_),
                    phys_gap_db_fin=np.zeros(0, dtype=np.float64),
                    nd_gap_db_fin=np.zeros(0, dtype=np.float64),
                    has_disagree=False,
                    fg_eff=fge_q,
                    c1_joint_prob_fin=np.zeros(0, dtype=np.float64),
                    c1_active_fin=np.zeros(0, dtype=np.bool_),
                    c1_x_fin=np.zeros((0, len(C1_JOINT_FEATURE_NAMES)), dtype=np.float64),
                )
            )
            continue

        # Step 2: Freeze Top-16/20 unified canonical finalist slate F_q (including C1-active DB keys!)
        db_keys = [k for k, v in by_key.items() if v["is_db"]]
        edit_only_keys = [k for k, v in by_key.items() if (not v["is_db"]) and v["is_edit"]]
        wri_only_keys = [k for k, v in by_key.items() if (not v["is_db"]) and v["is_wri"]]

        def _is_c1_active_rec(v: dict[str, Any]) -> bool:
            if not v["is_db"]:
                return False
            if v["c1_prob"] < float(cfg.c1_soft_floor):
                return False
            if v["c1_nm"] < float(base_cfg.c1_min_peaks):
                return False
            return not (math.isfinite(v["c1_pair"]) and v["c1_pair"] < float(cfg.c1_pair_floor))

        top_db_phys = sorted(db_keys, key=lambda k: (-by_key[k]["u_phys"], k))[: cfg.k_db_phys]
        top_db_full = sorted(db_keys, key=lambda k: (-by_key[k]["u_full"], k))[: cfg.k_db_full]
        top_edit = sorted(edit_only_keys, key=lambda k: (-by_key[k]["u_nd"], k))[: cfg.k_edit_sa]
        top_wri = sorted(wri_only_keys, key=lambda k: (-by_key[k]["u_nd"], k))[: cfg.k_wri_sa]
        c1_active_keys = [k for k in db_keys if _is_c1_active_rec(by_key[k])]

        fin_keys = sorted(set(top_db_phys) | set(top_db_full) | set(top_edit) | set(top_wri) | set(c1_active_keys))
        m = len(fin_keys)

        f_is_db = np.array([by_key[k]["is_db"] for k in fin_keys], dtype=np.bool_)
        f_is_edit = np.array([(not by_key[k]["is_db"]) and by_key[k]["is_edit"] for k in fin_keys], dtype=np.bool_)
        f_is_wri = np.array([(not by_key[k]["is_db"]) and by_key[k]["is_wri"] for k in fin_keys], dtype=np.bool_)
        f_multi_db_nd = np.array([by_key[k]["is_db"] and (by_key[k]["is_edit"] or by_key[k]["is_wri"]) for k in fin_keys], dtype=np.bool_)
        f_up = np.array([by_key[k]["u_phys"] for k in fin_keys], dtype=np.float64)
        f_up_c1 = np.array([by_key[k]["u_phys_c1"] for k in fin_keys], dtype=np.float64)
        f_uf = np.array([by_key[k]["u_full"] if by_key[k]["is_db"] else 0.0 for k in fin_keys], dtype=np.float64)
        f_un = np.array([by_key[k]["u_nd"] for k in fin_keys], dtype=np.float64)
        f_j = np.clip(np.array([by_key[k]["j"] for k in fin_keys], dtype=np.float64), -4.0, 3.0)
        f_c1_active = np.array([_is_c1_active_rec(by_key[k]) for k in fin_keys], dtype=np.bool_)

        has_db = bool(f_is_db.any())
        has_nd = bool((~f_is_db).any())

        max_up_all = float(np.max(f_up))
        max_un_all = float(np.max(f_un))
        max_j_all = float(np.max(f_j))
        second_up = float(np.partition(f_up, -2)[-2]) if m >= 2 else (max_up_all - 1.0)
        second_un = float(np.partition(f_un, -2)[-2]) if m >= 2 else (max_un_all - 1.0)

        if has_db:
            db_pos = np.flatnonzero(f_is_db)
            top_db_p_i = int(db_pos[min(range(len(db_pos)), key=lambda i: (-f_up[db_pos[i]], fin_keys[db_pos[i]]))])
            top_db_f_i = int(db_pos[min(range(len(db_pos)), key=lambda i: (-f_uf[db_pos[i]], fin_keys[db_pos[i]]))])
            max_up_db = float(f_up[top_db_p_i])
            uf_at_top_phys = float(f_uf[top_db_p_i])
            second_up_db = float(np.partition(f_up[db_pos], -2)[-2]) if len(db_pos) >= 2 else (max_up_db - 1.0)
            u_phys_top1_margin_q = float(np.clip(max_up_db - second_up_db, 0.0, 4.0))
            top_full_phys_gap_q = float(np.clip(f_up[top_db_f_i] - max_up_db, -4.0, 0.0))
            max_un_db = float(np.max(f_un[db_pos]))
            max_j_db = float(np.max(f_j[db_pos]))
            has_disagree = top_db_p_i != top_db_f_i
            is_db_top_phys = np.zeros(m, dtype=np.float64)
            is_db_top_phys[top_db_p_i] = 1.0
            is_db_top_full = np.zeros(m, dtype=np.float64)
            is_db_top_full[top_db_f_i] = 1.0
        else:
            max_up_db = max_up_all
            uf_at_top_phys = 0.0
            u_phys_top1_margin_q = 0.0
            top_full_phys_gap_q = 0.0
            max_un_db = max_un_all
            max_j_db = -2.0
            has_disagree = False
            is_db_top_phys = np.zeros(m, dtype=np.float64)
            is_db_top_full = np.zeros(m, dtype=np.float64)

        max_j_nd = float(np.max(f_j[~f_is_db])) if has_nd else -2.0

        # Group A1: Zero-anchored rival-specific DB physics & physics-gated prior trust
        # (100% DECOUPLED from query-wide `fg_eff`; max over DB is ALWAYS 0.0 so the
        # DB-vs-non-DB decision boundary has zero shift!)
        if has_db:
            p_scale = max(float(cfg.prior_phys_scale), 1e-3)
            pg_raw = f_up - max_up_db  # <= 0 on DB
            pd_raw = np.clip((f_uf - uf_at_top_phys) - p_scale * pg_raw, -6.0, 6.0)
            g_sig = _sigmoid(float(cfg.prior_sig_beta) * (pg_raw + float(cfg.prior_sig_tau)))
            g_exp = np.exp(-float(cfg.prior_exp_alpha) * np.abs(pg_raw))
            s_db_sig = ((p_scale + float(cfg.beta_db_phys)) * pg_raw + g_sig * pd_raw) / p_scale
            s_db_exp = ((p_scale + float(cfg.beta_db_phys)) * pg_raw + g_exp * pd_raw) / p_scale
            max_sig_db = float(np.max(s_db_sig[f_is_db]))
            max_exp_db = float(np.max(s_db_exp[f_is_db]))
            db_rival_sig_gap = np.where(f_is_db, np.clip(s_db_sig - max_sig_db, -8.0, 0.0), 0.0)
            db_rival_exp_gap = np.where(f_is_db, np.clip(s_db_exp - max_exp_db, -8.0, 0.0), 0.0)
            db_phys_gap = np.where(f_is_db, np.clip(pg_raw, -8.0, 0.0), 0.0)
        else:
            db_rival_sig_gap = np.zeros(m, dtype=np.float64)
            db_rival_exp_gap = np.zeros(m, dtype=np.float64)
            db_phys_gap = np.zeros(m, dtype=np.float64)

        # Group A2: 5-Engine Orthogonal Per-Engine DB Gaps + Consensus & Non-DB Win Fraction
        # (All DB gaps are strictly zero-anchored <= 0.0 on DB, 0.0 on non-DB, decoupled from fg_eff!)
        db_eng_gaps: dict[str, np.ndarray] = {}
        eng_r1_votes = np.zeros(m, dtype=np.float64)
        nd_eng_wins = np.zeros(m, dtype=np.float64)
        n_avail_eng = 0
        for ename, sfloor in FIVE_PHYSICS_ENGINES:
            vals = np.array([by_key[k]["sensors"][ename] for k in fin_keys], dtype=np.float64)
            fin = np.isfinite(vals)
            fin_db = fin & f_is_db
            if has_db and bool(fin_db.any()):
                n_avail_eng += 1
                mx_e = float(np.max(vals[fin_db]))
                sd_e = max(float(np.std(vals[fin_db])), float(sfloor))
                z_e = np.where(fin_db, np.clip((vals - mx_e) / sd_e, -6.0, 0.0), 0.0)
                db_eng_gaps[ename] = z_e
                eng_r1_votes += np.where(fin_db & (vals >= mx_e - 1e-9), 1.0, 0.0)
                nd_eng_wins += np.where(fin & (~f_is_db) & (vals > mx_e), 1.0, 0.0)
            else:
                db_eng_gaps[ename] = np.zeros(m, dtype=np.float64)

        if n_avail_eng > 0 and has_db:
            db_eng_r1_frac = np.where(f_is_db, eng_r1_votes / float(n_avail_eng), 0.0)
            eng_agree_q = float(np.max(db_eng_r1_frac[f_is_db]))
            db_eng_r1_gap = np.where(f_is_db, db_eng_r1_frac - eng_agree_q, 0.0)
            nd_eng_win_frac = np.where(~f_is_db, nd_eng_wins / float(n_avail_eng), 0.0) * fge_scale
        else:
            db_eng_r1_frac = np.zeros(m, dtype=np.float64)
            eng_agree_q = 0.0
            db_eng_r1_gap = np.zeros(m, dtype=np.float64)
            nd_eng_win_frac = np.zeros(m, dtype=np.float64)

        # Group A2b: First-class `su33_s_duel` DB finalist gap (resolves via `su31_s_duel`,
        # zero-anchored <= 0.0 on DB, neutral mean on unscored DB finalists, 0.0 on non-DB,
        # 100% decoupled from `fg_eff > 0`!).
        duel_vals = np.array([by_key[k]["sensors"]["su31_s_duel"] for k in fin_keys], dtype=np.float64)
        fin_duel_db = f_is_db & np.isfinite(duel_vals) & (np.abs(duel_vals) > 1e-12)
        if has_db and int(fin_duel_db.sum()) >= 2:
            mx_duel_db = float(np.max(duel_vals[fin_duel_db]))
            sd_duel_db = max(float(np.std(duel_vals[fin_duel_db])), 0.50)
            mn_duel_db = float(np.mean(duel_vals[fin_duel_db]))
            db_su33_duel_gap = np.where(
                fin_duel_db,
                np.clip((duel_vals - mx_duel_db) / sd_duel_db, -6.0, 0.0),
                np.where(f_is_db, np.clip((mn_duel_db - mx_duel_db) / sd_duel_db, -4.0, 0.0), 0.0),
            )
        else:
            db_su33_duel_gap = np.zeros(m, dtype=np.float64)

        # Group A3: Continuous Inner-OOF Calibrated C1xPhysics Joint Log-Odds Evidence.
        # Computed strictly over the deterministic booster-free pure-physics DB context
        # (`top_db_c1_phys | c1_active_keys`) so train and serve C1 features are 0.0 ULP identical!
        c1_p_arr = np.array([by_key[k]["c1_prob"] for k in fin_keys], dtype=np.float64)
        top_db_c1_phys = sorted(db_keys, key=lambda k: (-by_key[k]["u_phys_c1"], k))[: cfg.k_db_phys]
        c1_ctx_keys = sorted(set(top_db_c1_phys) | set(c1_active_keys))
        max_c1_p_db = max((by_key[k]["c1_prob"] for k in c1_ctx_keys), default=0.0)
        c1_eng_r1_votes = np.zeros(m, dtype=np.float64)
        c1_eng_z_sum = np.zeros(m, dtype=np.float64)
        c1_eng_z_cnt = np.zeros(m, dtype=np.float64)
        n_c1_avail_eng = 0
        if c1_ctx_keys:
            for ename, sfloor in FIVE_PHYSICS_ENGINES:
                ctx_vals = np.array([by_key[k]["sensors"][ename] for k in c1_ctx_keys], dtype=np.float64)
                ctx_fin = np.isfinite(ctx_vals)
                if not bool(ctx_fin.any()):
                    continue
                n_c1_avail_eng += 1
                mx_ec = float(np.max(ctx_vals[ctx_fin]))
                sd_ec = max(float(np.std(ctx_vals[ctx_fin])), float(sfloor))
                vals = np.array([by_key[k]["sensors"][ename] for k in fin_keys], dtype=np.float64)
                fin_db = np.isfinite(vals) & f_is_db
                z_ec = np.where(fin_db, np.clip((vals - mx_ec) / sd_ec, -6.0, 0.0), 0.0)
                c1_eng_r1_votes += np.where(fin_db & (vals >= mx_ec - 1e-9), 1.0, 0.0)
                c1_eng_z_sum += np.where(fin_db, z_ec, 0.0)
                c1_eng_z_cnt += np.where(fin_db, 1.0, 0.0)
        if n_c1_avail_eng > 0 and has_db:
            c1_eng_r1_frac = np.where(f_is_db, c1_eng_r1_votes / float(n_c1_avail_eng), 0.0)
            c1_eng_mean_z = np.where(f_is_db & (c1_eng_z_cnt > 0.0), c1_eng_z_sum / np.maximum(c1_eng_z_cnt, 1.0), 0.0)
        else:
            c1_eng_r1_frac = np.zeros(m, dtype=np.float64)
            c1_eng_mean_z = np.zeros(m, dtype=np.float64)

        c1_p_clip = np.clip(c1_p_arr, 1e-4, 0.9995)
        c1_logit_p = np.clip(np.log(c1_p_clip / (1.0 - c1_p_clip)), -6.0, 8.0)
        c1_prob_gap_best = np.where(f_is_db, c1_p_arr - max_c1_p_db, -1.0)
        c1_marg_v = np.array([by_key[k]["c1_marg"] if math.isfinite(by_key[k]["c1_marg"]) else 0.0 for k in fin_keys], dtype=np.float64)
        c1_pair_v = np.array([by_key[k]["c1_pair"] if math.isfinite(by_key[k]["c1_pair"]) else 0.0 for k in fin_keys], dtype=np.float64)
        c1_nm_v = np.array([by_key[k]["c1_nm"] for k in fin_keys], dtype=np.float64)
        c1_compat_v = np.array([by_key[k]["c1_compat"] for k in fin_keys], dtype=np.float64)
        c1_pg_v = np.where(f_is_db, np.clip(np.maximum(0.0, best_db_c1_p - f_up_c1), 0.0, 6.0), 6.0)
        c1_is_top_p = np.where(f_is_db & (c1_pg_v <= 1e-9), 1.0, 0.0)
        x_c1 = np.column_stack(
            [
                c1_logit_p,
                c1_prob_gap_best,
                np.clip(c1_marg_v, -4.0, 6.0),
                np.clip(c1_pair_v, -4.0, 8.0),
                np.log1p(np.clip(c1_nm_v, 0.0, 200.0)),
                np.clip(c1_compat_v, 0.0, 1.0),
                c1_pg_v,
                c1_is_top_p,
                c1_eng_r1_frac,
                np.clip(c1_eng_mean_z, -4.0, 0.0),
            ]
        )
        if c1_models_by_qid is not None:
            # Strict OOF mode: NEVER fall back to an in-sample model; missing/failed fold maps to neutral 0.0.
            q_c1_models = c1_models_by_qid.get(qid, ())
            allow_c1_fb = False
        else:
            q_c1_models = c1_joint_models
            allow_c1_fb = True
        if cfg.use_continuous_c1 and has_db:
            c1_j_logit, c1_j_prob = _score_c1_joint_models(
                x_c1, f_c1_active, q_c1_models, allow_fallback=allow_c1_fb
            )
            db_c1_joint_ev = np.where(f_c1_active, np.clip(np.maximum(0.0, c1_j_logit - float(cfg.c1_ev_offset)), 0.0, 6.0), 0.0)
            db_c1_cal_prob = np.where(f_c1_active & (c1_j_prob >= 0.25), c1_j_prob, 0.0)
        else:
            c1_j_prob = np.zeros(m, dtype=np.float64)
            db_c1_joint_ev = np.zeros(m, dtype=np.float64)
            db_c1_cal_prob = np.zeros(m, dtype=np.float64)

        # Group A4: Top-K IsoDiff-v3 Finalist Arbitration (strictly inside finalist posterior,
        # zero 96-row LGBM truncation mismatch, zero-anchored <= 0.0 on DB & 0.0 ULP fg_eff invariant!).
        if cfg.use_isodiff_finalist:
            f_iso_gate = np.array([by_key[k]["iso_gate"] for k in fin_keys], dtype=np.float64)
            f_iso_delta = np.array([by_key[k]["iso_delta"] for k in fin_keys], dtype=np.float64)
            f_iso_score = np.array([by_key[k]["iso_score"] for k in fin_keys], dtype=np.float64)
            f_iso_scored = (f_iso_gate > 0.0) & np.isfinite(f_iso_delta)
            f_iso_gated_delta = np.where(f_iso_scored, f_iso_gate * f_iso_delta, np.nan)
            iso_gate_q = float(np.max(f_iso_gate[f_iso_scored])) if bool(f_iso_scored.any()) else 0.0

            fin_iso_db = f_is_db & f_iso_scored
            if has_db and int(fin_iso_db.sum()) >= 2:
                mx_id_db = float(np.max(f_iso_gated_delta[fin_iso_db]))
                sd_id_db = max(float(np.std(f_iso_gated_delta[fin_iso_db])), 0.50)
                mn_id_db = float(np.mean(f_iso_gated_delta[fin_iso_db]))
                db_isodiff_gap = np.where(
                    fin_iso_db,
                    np.clip((f_iso_gated_delta - mx_id_db) / sd_id_db, -6.0, 0.0),
                    np.where(f_is_db, np.clip((mn_id_db - mx_id_db) / sd_id_db, -4.0, 0.0), 0.0),
                )
            else:
                db_isodiff_gap = np.zeros(m, dtype=np.float64)

            fin_iso_sc_db = fin_iso_db & np.isfinite(f_iso_score)
            if has_db and int(fin_iso_sc_db.sum()) >= 2:
                mx_is_db = float(np.max(f_iso_score[fin_iso_sc_db]))
                sd_is_db = max(float(np.std(f_iso_score[fin_iso_sc_db])), 1.00)
                mn_is_db = float(np.mean(f_iso_score[fin_iso_sc_db]))
                db_isodiff_score_gap = np.where(
                    fin_iso_sc_db,
                    np.clip((f_iso_score - mx_is_db) / sd_is_db, -6.0, 0.0),
                    np.where(f_is_db, np.clip((mn_is_db - mx_is_db) / sd_is_db, -4.0, 0.0), 0.0),
                )
            else:
                db_isodiff_score_gap = np.zeros(m, dtype=np.float64)

            if has_db and bool(fin_iso_db.any()):
                mx_id_db_lead = float(np.max(f_iso_gated_delta[fin_iso_db]))
                isodiff_delta_lead_db = (
                    np.where((~f_is_db) & f_iso_scored, np.clip((f_iso_gated_delta - mx_id_db_lead) / 1.0, -3.0, 3.0), 0.0)
                    * fge_scale
                )
            else:
                isodiff_delta_lead_db = np.zeros(m, dtype=np.float64)

            if has_db and bool(fin_iso_sc_db.any()):
                mx_is_db_lead = float(np.max(f_iso_score[fin_iso_sc_db]))
                isodiff_score_lead_db = (
                    np.where(
                        (~f_is_db) & f_iso_scored & np.isfinite(f_iso_score),
                        np.clip((f_iso_score - mx_is_db_lead) / 1.5, -3.0, 3.0),
                        0.0,
                    )
                    * fge_scale
                )
            else:
                isodiff_score_lead_db = np.zeros(m, dtype=np.float64)
        else:
            iso_gate_q = 0.0
            db_isodiff_gap = np.zeros(m, dtype=np.float64)
            db_isodiff_score_gap = np.zeros(m, dtype=np.float64)
            isodiff_delta_lead_db = np.zeros(m, dtype=np.float64)
            isodiff_score_lead_db = np.zeros(m, dtype=np.float64)

        # Group B: Shared equal-evidence per-sensor leads relative to best DB
        phys_gap_top_db = np.clip(f_up - max_up_db, -4.0, 4.0)
        nd_gap_top_db = np.clip(f_un - max_un_db, -4.0, 4.0)
        phys_margin_2nd = np.clip(f_up - second_up, -4.0, 4.0)
        nd_margin_2nd = np.clip(f_un - second_un, -4.0, 4.0)
        abs_fit_j_gap_top = np.clip(f_j - max_j_all, -4.0, 0.0)

        sensor_lead_db: dict[str, np.ndarray] = {}
        sensor_best_val: dict[str, float] = {}
        sensor_has_val: dict[str, bool] = {}
        for sname, sscale in all_sensor_specs:
            vals = np.array([by_key[k]["sensors"][sname] for k in fin_keys], dtype=np.float64)
            fin = np.isfinite(vals)
            if fin.any():
                mx_s = float(np.max(vals[fin]))
                sensor_best_val[sname] = mx_s
                sensor_has_val[sname] = True
                if has_db and bool((fin & f_is_db).any()):
                    mx_db_s = float(np.max(vals[fin & f_is_db]))
                    lead_s = np.where(fin & (~f_is_db), np.clip((vals - mx_db_s) / sscale, -3.0, 3.0), 0.0)
                else:
                    lead_s = np.zeros(m, dtype=np.float64)
            else:
                sensor_best_val[sname] = 0.0
                sensor_has_val[sname] = False
                lead_s = np.zeros(m, dtype=np.float64)
            sensor_lead_db[sname] = lead_s * fge_scale

        best_fwd6_expl_q = float(np.clip(sensor_best_val["fwd6_expl"], 0.0, 1.0))

        # Group C: Non-DB equal-evidence challenger terms
        edit_f = f_is_edit.astype(np.float64) * fge_scale
        wri_f = f_is_wri.astype(np.float64) * fge_scale
        multi_f = f_multi_db_nd.astype(np.float64)
        nd_f = (~f_is_db).astype(np.float64) * fge_scale
        max_un_nd = float(np.max(f_un[~f_is_db])) if has_nd else max_un_all
        nd_within_gap = np.where(~f_is_db, np.clip(f_un - max_un_nd, -8.0, 0.0), 0.0)
        nd_both_deficit = nd_f * np.minimum(0.0, np.maximum(nd_gap_top_db, phys_gap_top_db))

        x_fin = np.column_stack(
            [
                db_rival_sig_gap,
                db_rival_exp_gap,
                db_phys_gap,
                db_eng_r1_gap,
                db_eng_gaps["fwd6_lce"],
                db_eng_gaps["e2e_v10"],
                db_eng_gaps["e2e_v2"],
                db_eng_gaps["su31_score"],
                db_su33_duel_gap,
                db_eng_gaps["sdelta_score"],
                db_isodiff_gap,
                db_isodiff_score_gap,
                db_c1_joint_ev,
                db_c1_cal_prob,
                multi_f,
                abs_fit_j_gap_top,
                sensor_lead_db["fwd6_lce"],
                sensor_lead_db["fwd6_expl"],
                sensor_lead_db["e2e_v10"],
                sensor_lead_db["e2e_v2"],
                sensor_lead_db["s1u_v5"],
                sensor_lead_db["fh_logp"],
                sensor_lead_db["su31_score"],
                sensor_lead_db["su31_ll_fwd"],
                sensor_lead_db["su31_r_cross"],
                sensor_lead_db["su31_s_duel"],
                sensor_lead_db["sdelta_score"],
                isodiff_delta_lead_db,
                isodiff_score_lead_db,
                edit_f,
                wri_f,
                nd_within_gap,
                edit_f * nd_gap_top_db,
                wri_f * nd_gap_top_db,
                edit_f * phys_gap_top_db,
                wri_f * phys_gap_top_db,
                nd_both_deficit,
                nd_f * sa_logit_q,
                nd_eng_win_frac,
            ]
        )

        # Compact non-linear interaction matrix for 2-layer SiLU Residual MLP
        x_mlp = np.column_stack(
            [
                f_is_db.astype(np.float64),
                f_is_edit.astype(np.float64),
                f_is_wri.astype(np.float64),
                db_rival_sig_gap,
                db_rival_exp_gap,
                db_phys_gap,
                db_eng_r1_frac,
                db_eng_gaps["fwd6_lce"],
                db_eng_gaps["e2e_v10"],
                db_eng_gaps["e2e_v2"],
                db_eng_gaps["su31_score"],
                db_su33_duel_gap,
                db_eng_gaps["sdelta_score"],
                db_isodiff_gap,
                db_isodiff_score_gap,
                np.full(m, iso_gate_q, dtype=np.float64),
                np.full(m, eng_agree_q, dtype=np.float64),
                np.full(m, best_fwd6_expl_q, dtype=np.float64),
                np.full(m, log_n_scans_q, dtype=np.float64),
                db_c1_joint_ev,
                db_c1_cal_prob,
                is_db_top_phys,
                is_db_top_full,
                np.full(m, u_phys_top1_margin_q, dtype=np.float64),
                np.full(m, top_full_phys_gap_q, dtype=np.float64),
                nd_within_gap,
                phys_gap_top_db,
                nd_gap_top_db,
                phys_margin_2nd,
                nd_margin_2nd,
                f_j,
                np.full(m, sa_logit_q, dtype=np.float64),
                sensor_lead_db["fwd6_lce"],
                sensor_lead_db["e2e_v10"],
                sensor_lead_db["su31_score"],
                sensor_lead_db["su31_s_duel"],
                sensor_lead_db["sdelta_score"],
                isodiff_delta_lead_db,
                isodiff_score_lead_db,
                nd_eng_win_frac,
            ]
        )

        x_out = np.array(
            [
                max_j_all,
                max_j_db,
                max_j_nd,
                fge_q,
                p_ab_q,
                float(np.clip(max_up_all - second_up, 0.0, 5.0)),
                float(np.clip(max_un_all - second_un, 0.0, 5.0)),
                1.0 if has_db else 0.0,
                1.0 if has_nd else 0.0,
                math.log1p(float(m)),
                best_fwd6_expl_q,
                float(np.clip((sensor_best_val["s1u_v5"] - 14.0) / 3.0, -4.0, 4.0)) if sensor_has_val["s1u_v5"] else 0.0,
                float(np.clip(sensor_best_val["su31_score"], -5.0, 5.0)),
            ],
            dtype=np.float64,
        )

        slates.append(
            QueryFinalistSlate(
                qid=qid,
                keys=fin_keys,
                x_fin=x_fin,
                x_mlp=x_mlp,
                x_out=x_out,
                is_db_fin=f_is_db,
                phys_gap_db_fin=phys_gap_top_db,
                nd_gap_db_fin=nd_gap_top_db,
                has_disagree=has_disagree,
                fg_eff=fge_q,
                c1_joint_prob_fin=c1_j_prob,
                c1_active_fin=f_c1_active,
                c1_x_fin=x_c1,
            )
        )
    return slates


# ---------------------------------------------------------------------------
# Regularized 2-Layer SiLU Residual MLP Exact-Key Posterior Model
# ---------------------------------------------------------------------------


def _silu_and_grad(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = _sigmoid(u)
    return u * s, s * (1.0 + u * (1.0 - s))


@dataclass
class UnifiedExactKeyModel:
    """Joint exact-key posterior over `{finalist_1, ..., finalist_M, OUTSIDE_FINALISTS}` with SiLU Residual MLP."""

    fin_feature_names: tuple[str, ...]
    mlp_feature_names: tuple[str, ...]
    out_feature_names: tuple[str, ...]
    fin_w: np.ndarray
    mlp_mu: np.ndarray
    mlp_sd: np.ndarray
    mlp_w1: np.ndarray  # (D_mlp, H)
    mlp_b1: np.ndarray  # (H,)
    mlp_w2: np.ndarray  # (H,)
    out_mu: np.ndarray
    out_sd: np.ndarray
    out_w: np.ndarray
    out_bias: float
    nondb_logit_shift: float = 0.0

    def predict_query_logits(
        self,
        x_fin: np.ndarray,
        x_out: np.ndarray,
        *,
        x_mlp: np.ndarray | None = None,
        fg_eff: float = 1.0,
        is_db_fin: np.ndarray | None = None,
        nondb_shift_override: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return unnormalized `(z_fin, z_out)` logits over `{F_q, OUTSIDE_FINALISTS}`."""
        m = len(x_fin)
        if m == 0:
            return np.zeros(0, dtype=np.float64), 0.0
        z_fin = np.clip(x_fin, -8.0, 8.0) @ self.fin_w
        if x_mlp is not None and self.mlp_w1.size > 0 and fg_eff > 0.0:
            xm = np.clip((x_mlp - self.mlp_mu) / self.mlp_sd, -6.0, 6.0)
            pre = xm @ self.mlp_w1 + self.mlp_b1
            h = pre * _sigmoid(pre)
            mlp_out = h @ self.mlp_w2
            if is_db_fin is not None:
                mlp_scale = np.where(is_db_fin, 1.0, float(fg_eff))
                z_fin = z_fin + mlp_scale * mlp_out
            else:
                z_fin = z_fin + float(fg_eff) * mlp_out
        sh = self.nondb_logit_shift if nondb_shift_override is None else float(nondb_shift_override)
        if sh != 0.0 and is_db_fin is not None:
            z_fin = np.where(is_db_fin, z_fin, z_fin + sh)
        xo = np.clip((x_out - self.out_mu) / self.out_sd, -6.0, 6.0)
        z_out = float(xo @ self.out_w + self.out_bias)
        return z_fin, z_out

    def predict_query(
        self,
        x_fin: np.ndarray,
        x_out: np.ndarray,
        *,
        x_mlp: np.ndarray | None = None,
        fg_eff: float = 1.0,
        is_db_fin: np.ndarray | None = None,
        nondb_shift_override: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return `(log_p_fin, log_p_out)` strictly normalized over `{F_q, OUTSIDE_FINALISTS}`."""
        m = len(x_fin)
        if m == 0:
            return np.zeros(0, dtype=np.float64), 0.0
        z_fin, z_out = self.predict_query_logits(
            x_fin,
            x_out,
            x_mlp=x_mlp,
            fg_eff=fg_eff,
            is_db_fin=is_db_fin,
            nondb_shift_override=nondb_shift_override,
        )
        all_z = np.empty(m + 1, dtype=np.float64)
        all_z[:m] = z_fin
        all_z[m] = z_out
        lp = _log_softmax_1d(all_z)
        return lp[:m], float(lp[m])

    def to_dict(self) -> dict[str, Any]:
        return {
            "fin_feature_names": list(self.fin_feature_names),
            "mlp_feature_names": list(self.mlp_feature_names),
            "out_feature_names": list(self.out_feature_names),
            "fin_w": self.fin_w.tolist(),
            "mlp_mu": self.mlp_mu.tolist(),
            "mlp_sd": self.mlp_sd.tolist(),
            "mlp_w1": self.mlp_w1.tolist(),
            "mlp_b1": self.mlp_b1.tolist(),
            "mlp_w2": self.mlp_w2.tolist(),
            "out_mu": self.out_mu.tolist(),
            "out_sd": self.out_sd.tolist(),
            "out_w": self.out_w.tolist(),
            "out_bias": float(self.out_bias),
            "nondb_logit_shift": float(self.nondb_logit_shift),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> UnifiedExactKeyModel:
        d_mlp = len(d.get("mlp_feature_names", ()))
        return cls(
            fin_feature_names=tuple(str(c) for c in d["fin_feature_names"]),
            mlp_feature_names=tuple(str(c) for c in d.get("mlp_feature_names", ())),
            out_feature_names=tuple(str(c) for c in d["out_feature_names"]),
            fin_w=np.asarray(d["fin_w"], dtype=np.float64),
            mlp_mu=np.asarray(d.get("mlp_mu", np.zeros(d_mlp)), dtype=np.float64),
            mlp_sd=np.asarray(d.get("mlp_sd", np.ones(d_mlp)), dtype=np.float64),
            mlp_w1=np.asarray(d.get("mlp_w1", np.zeros((d_mlp, 0))), dtype=np.float64),
            mlp_b1=np.asarray(d.get("mlp_b1", np.zeros(0)), dtype=np.float64),
            mlp_w2=np.asarray(d.get("mlp_w2", np.zeros(0)), dtype=np.float64),
            out_mu=np.asarray(d["out_mu"], dtype=np.float64),
            out_sd=np.asarray(d["out_sd"], dtype=np.float64),
            out_w=np.asarray(d["out_w"], dtype=np.float64),
            out_bias=float(d["out_bias"]),
            nondb_logit_shift=float(d.get("nondb_logit_shift", 0.0)),
        )


def fit_unified_exact_key_model(
    slates: Sequence[QueryFinalistSlate],
    q_to_truth: Mapping[int, str],
    q_weights: Sequence[float],
    *,
    l2_fin: float = 6.0,
    l2_mlp: float = 15.0,
    l2_out: float = 6.0,
    mlp_hidden: int = 32,
    nondb_logit_shift: float = 0.0,
    seed: int = 20261206,
) -> UnifiedExactKeyModel:
    """Two-stage exact-key fit: (1) convex sign-constrained linear optimum, (2) joint SiLU Residual MLP."""
    d_fin = len(FIN_FEATURE_NAMES)
    d_mlp = len(MLP_FEATURE_NAMES)
    d_out = len(OUT_FEATURE_NAMES)
    h_dim = max(0, int(mlp_hidden))

    valid_slates: list[QueryFinalistSlate] = []
    targets: list[int] = []
    weights: list[float] = []
    for sl, w in zip(slates, q_weights, strict=True):
        if len(sl.keys) == 0 or w <= 0.0:
            continue
        tk = q_to_truth.get(sl.qid, "")
        if not tk:
            continue
        try:
            t_idx = sl.keys.index(tk)
        except ValueError:
            t_idx = len(sl.keys)
        valid_slates.append(sl)
        targets.append(t_idx)
        weights.append(float(w))

    if not valid_slates:
        return UnifiedExactKeyModel(
            fin_feature_names=FIN_FEATURE_NAMES,
            mlp_feature_names=MLP_FEATURE_NAMES,
            out_feature_names=OUT_FEATURE_NAMES,
            fin_w=np.zeros(d_fin, dtype=np.float64),
            mlp_mu=np.zeros(d_mlp, dtype=np.float64),
            mlp_sd=np.ones(d_mlp, dtype=np.float64),
            mlp_w1=np.zeros((d_mlp, h_dim), dtype=np.float64),
            mlp_b1=np.zeros(h_dim, dtype=np.float64),
            mlp_w2=np.zeros(h_dim, dtype=np.float64),
            out_mu=np.zeros(d_out, dtype=np.float64),
            out_sd=np.ones(d_out, dtype=np.float64),
            out_w=np.zeros(d_out, dtype=np.float64),
            out_bias=0.0,
            nondb_logit_shift=float(nondb_logit_shift),
        )

    xf_all = np.clip(np.vstack([sl.x_fin for sl in valid_slates]), -8.0, 8.0)
    xm_raw = np.vstack([sl.x_mlp for sl in valid_slates])
    mlp_mu = np.mean(xm_raw, axis=0)
    mlp_sd = np.maximum(np.std(xm_raw, axis=0), 1e-4)
    xm_norm = np.clip((xm_raw - mlp_mu) / mlp_sd, -6.0, 6.0)

    x_out_all = np.vstack([sl.x_out for sl in valid_slates])
    out_mu = np.mean(x_out_all, axis=0)
    out_sd = np.maximum(np.std(x_out_all, axis=0), 1e-4)
    xo_norm = np.clip((x_out_all - out_mu) / out_sd, -6.0, 6.0)

    q_beg = np.zeros(len(valid_slates), dtype=np.int64)
    q_end = np.zeros(len(valid_slates), dtype=np.int64)
    q_fge = np.zeros(len(valid_slates), dtype=np.float64)
    cur = 0
    for i, sl in enumerate(valid_slates):
        q_beg[i] = cur
        cur += len(sl.keys)
        q_end[i] = cur
        q_fge[i] = float(sl.fg_eff)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = max(float(w_arr.sum()), 1e-12)
    t_arr = np.asarray(targets, dtype=np.int64)

    q_lens = q_end - q_beg
    row_q_idx = np.repeat(np.arange(len(valid_slates), dtype=np.int64), q_lens)
    row_fge = q_fge[row_q_idx]
    row_is_db = np.concatenate([sl.is_db_fin for sl in valid_slates])
    row_mlp_scale = np.where(row_is_db, np.where(row_fge > 0.0, 1.0, 0.0), row_fge)
    is_in_fin = t_arr < q_lens
    pos_row_idx = q_beg[is_in_fin] + t_arr[is_in_fin]
    y_row = np.zeros(len(xf_all), dtype=np.float64)
    y_row[pos_row_idx] = 1.0
    y_out = (~is_in_fin).astype(np.float64)
    row_w = w_arr[row_q_idx]

    # Stage 1: Exact convex sign-constrained linear optimum
    def _lin_loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        wf = theta[:d_fin]
        wo = theta[d_fin : d_fin + d_out]
        bo = float(theta[d_fin + d_out])

        zf = xf_all @ wf
        zo = xo_norm @ wo + bo

        q_max = zo.copy()
        np.maximum.at(q_max, row_q_idx, zf)
        ef = np.exp(np.clip(zf - q_max[row_q_idx], -40.0, 0.0))
        eo = np.exp(np.clip(zo - q_max, -40.0, 0.0))
        denom = eo.copy()
        np.add.at(denom, row_q_idx, ef)
        lse = q_max + np.log(np.maximum(denom, 1e-15))

        pf = ef / denom[row_q_idx]
        po = eo / denom

        target_z = np.where(is_in_fin, zf[np.minimum(q_beg + t_arr, len(zf) - 1)], zo)
        nll = float(np.sum(w_arr * (lse - target_z))) / w_sum
        reg = 0.5 * (float(l2_fin) * float(np.dot(wf, wf)) + float(l2_out) * float(np.dot(wo, wo))) / w_sum
        loss = nll + reg

        diff_f = row_w * (pf - y_row) / w_sum
        diff_o = w_arr * (po - y_out) / w_sum
        grad = np.empty_like(theta)
        grad[:d_fin] = xf_all.T @ diff_f + (float(l2_fin) / w_sum) * wf
        grad[d_fin : d_fin + d_out] = xo_norm.T @ diff_o + (float(l2_out) / w_sum) * wo
        grad[d_fin + d_out] = float(np.sum(diff_o))
        return loss, grad

    lin_bounds: list[tuple[float | None, float | None]] = [(lo, hi) for _, lo, hi in FIN_FEATURE_SPECS]
    lin_bounds.extend([(None, None)] * (d_out + 1))

    th_lin0 = np.zeros(d_fin + d_out + 1, dtype=np.float64)
    th_lin0[FIN_FEATURE_NAMES.index("db_rival_sig_gap")] = 1.2
    th_lin0[FIN_FEATURE_NAMES.index("db_phys_gap")] = 0.5
    th_lin0[FIN_FEATURE_NAMES.index("nd_within_gap")] = 1.0
    th_lin0[FIN_FEATURE_NAMES.index("nd_both_deficit")] = 1.5
    res_lin = minimize(
        _lin_loss_and_grad, th_lin0, method="L-BFGS-B", jac=True, bounds=lin_bounds, options={"maxiter": 200, "ftol": 1e-9}
    )
    wf_opt = res_lin.x[:d_fin].copy()
    wo_opt = res_lin.x[d_fin : d_fin + d_out].copy()
    bo_opt = float(res_lin.x[d_fin + d_out])

    if h_dim == 0:
        return UnifiedExactKeyModel(
            fin_feature_names=FIN_FEATURE_NAMES,
            mlp_feature_names=MLP_FEATURE_NAMES,
            out_feature_names=OUT_FEATURE_NAMES,
            fin_w=wf_opt,
            mlp_mu=mlp_mu,
            mlp_sd=mlp_sd,
            mlp_w1=np.zeros((d_mlp, 0), dtype=np.float64),
            mlp_b1=np.zeros(0, dtype=np.float64),
            mlp_w2=np.zeros(0, dtype=np.float64),
            out_mu=out_mu,
            out_sd=out_sd,
            out_w=wo_opt,
            out_bias=bo_opt,
            nondb_logit_shift=float(nondb_logit_shift),
        )

    # Stage 2: Joint Residual SiLU MLP refinement initialized at exact convex optimum (w2 = 0)
    n_lin = d_fin + d_out + 1
    n_w1 = d_mlp * h_dim
    n_b1 = h_dim
    n_w2 = h_dim
    i_w1 = n_lin
    i_b1 = i_w1 + n_w1
    i_w2 = i_b1 + n_b1

    def _mlp_loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        wf = theta[:d_fin]
        wo = theta[d_fin : d_fin + d_out]
        bo = float(theta[d_fin + d_out])
        w1 = theta[i_w1:i_b1].reshape(d_mlp, h_dim)
        b1 = theta[i_b1:i_w2]
        w2 = theta[i_w2 : i_w2 + n_w2]

        pre = xm_norm @ w1 + b1  # (N, H)
        h, dh = _silu_and_grad(pre)
        zf = xf_all @ wf + row_mlp_scale * (h @ w2)
        zo = xo_norm @ wo + bo

        q_max = zo.copy()
        np.maximum.at(q_max, row_q_idx, zf)
        ef = np.exp(np.clip(zf - q_max[row_q_idx], -40.0, 0.0))
        eo = np.exp(np.clip(zo - q_max, -40.0, 0.0))
        denom = eo.copy()
        np.add.at(denom, row_q_idx, ef)
        lse = q_max + np.log(np.maximum(denom, 1e-15))

        pf = ef / denom[row_q_idx]
        po = eo / denom

        target_z = np.where(is_in_fin, zf[np.minimum(q_beg + t_arr, len(zf) - 1)], zo)
        nll = float(np.sum(w_arr * (lse - target_z))) / w_sum
        reg_lin = 0.5 * (float(l2_fin) * float(np.dot(wf, wf)) + float(l2_out) * float(np.dot(wo, wo))) / w_sum
        reg_mlp = 0.5 * float(l2_mlp) * (float(np.sum(w1 * w1)) + float(np.dot(w2, w2))) / w_sum
        loss = nll + reg_lin + reg_mlp

        diff_f = row_w * (pf - y_row) / w_sum
        diff_o = w_arr * (po - y_out) / w_sum
        diff_mlp = diff_f * row_mlp_scale

        g_wf = xf_all.T @ diff_f + (float(l2_fin) / w_sum) * wf
        g_wo = xo_norm.T @ diff_o + (float(l2_out) / w_sum) * wo
        g_bo = float(np.sum(diff_o))

        g_w2 = h.T @ diff_mlp + (float(l2_mlp) / w_sum) * w2
        g_pre = (diff_mlp[:, None] * w2[None, :]) * dh
        g_w1 = xm_norm.T @ g_pre + (float(l2_mlp) / w_sum) * w1
        g_b1 = np.sum(g_pre, axis=0)

        grad = np.empty_like(theta)
        grad[:d_fin] = g_wf
        grad[d_fin : d_fin + d_out] = g_wo
        grad[d_fin + d_out] = g_bo
        grad[i_w1:i_b1] = g_w1.ravel()
        grad[i_b1:i_w2] = g_b1
        grad[i_w2 : i_w2 + n_w2] = g_w2
        return loss, grad

    rng = np.random.default_rng(seed)
    th0 = np.zeros(n_lin + n_w1 + n_b1 + n_w2, dtype=np.float64)
    th0[:d_fin] = wf_opt
    th0[d_fin : d_fin + d_out] = wo_opt
    th0[d_fin + d_out] = bo_opt
    th0[i_w1:i_b1] = rng.normal(0.0, 0.08, size=n_w1)
    # w2 starts at small deterministic values to break symmetry near the convex optimum
    th0[i_w2 : i_w2 + n_w2] = rng.normal(0.0, 0.01, size=n_w2)

    all_bounds = lin_bounds + [(None, None)] * (n_w1 + n_b1 + n_w2)
    res_mlp = minimize(
        _mlp_loss_and_grad,
        th0,
        method="L-BFGS-B",
        jac=True,
        bounds=all_bounds,
        options={"maxiter": 140, "ftol": 1e-8},
    )
    th = res_mlp.x
    return UnifiedExactKeyModel(
        fin_feature_names=FIN_FEATURE_NAMES,
        mlp_feature_names=MLP_FEATURE_NAMES,
        out_feature_names=OUT_FEATURE_NAMES,
        fin_w=th[:d_fin].copy(),
        mlp_mu=mlp_mu,
        mlp_sd=mlp_sd,
        mlp_w1=th[i_w1:i_b1].reshape(d_mlp, h_dim).copy(),
        mlp_b1=th[i_b1:i_w2].copy(),
        mlp_w2=th[i_w2 : i_w2 + n_w2].copy(),
        out_mu=out_mu,
        out_sd=out_sd,
        out_w=th[d_fin : d_fin + d_out].copy(),
        out_bias=float(th[d_fin + d_out]),
        nondb_logit_shift=float(nondb_logit_shift),
    )


# ---------------------------------------------------------------------------
# Fold Model & End-to-End Training (Zero Inner-Fold Leakage)
# ---------------------------------------------------------------------------


@dataclass
class ExactKeyFoldModel:
    """One outer fold of Issuer v3.3 (base Slim heads + base4 FitGateV2 + C1JointModel + Residual MLP Exact-Key Posterior)."""

    fold: int
    base_fold: CleanSlimFoldModel
    exact_key_model: UnifiedExactKeyModel
    fit_gate_v31: FitGateV2Model | None = None
    c1_joint_model: RegularizedLogisticModel | None = None


def _eval_exact_key_inner_mrr(
    slates: Sequence[QueryFinalistSlate],
    model: UnifiedExactKeyModel,
    q_to_truth: Mapping[int, str],
    q_to_cls: Mapping[int, str],
    q_to_pool: Mapping[int, str],
    *,
    nondb_shift: float = 0.0,
    r1_nd_phys_floor: float = -0.22,
    r1_nd_jdiff_floor: float = 0.65,
) -> float:
    num = 0.0
    den = 0.0
    for sl in slates:
        tk = q_to_truth.get(sl.qid, "")
        if not tk or not sl.keys:
            continue
        cls = q_to_cls.get(sl.qid, "C2")
        pool = q_to_pool.get(sl.qid, "lib")
        w_q = 5.0 if (pool == "np" and cls in ("C1", "C2")) else (3.5 if cls in ("C1", "C2") else 1.0)
        lp_fin, _ = model.predict_query(
            sl.x_fin,
            sl.x_out,
            x_mlp=sl.x_mlp,
            fg_eff=sl.fg_eff,
            is_db_fin=sl.is_db_fin,
            nondb_shift_override=nondb_shift,
        )
        if bool(sl.is_db_fin.any()) and bool((~sl.is_db_fin).any()):
            best_db_lp = float(np.max(lp_fin[sl.is_db_fin]))
            r1_ok = (sl.phys_gap_db_fin >= r1_nd_phys_floor) | (sl.nd_gap_db_fin >= r1_nd_jdiff_floor)
            blocked = (~sl.is_db_fin) & (~r1_ok)
            if blocked.any():
                lp_fin = np.where(blocked, np.minimum(lp_fin, best_db_lp - 2.00), lp_fin)
        ord_k = sorted(range(len(sl.keys)), key=lambda i: (-float(lp_fin[i]), sl.keys[i]))
        rr = 0.0
        for rk, i in enumerate(ord_k[:25], start=1):
            if sl.keys[i] == tk:
                rr = 1.0 / float(rk)
                break
        num += w_q * rr
        den += w_q
    return num / max(den, 1e-12)


def _compute_disjoint_oof_meta_preds(
    x_da: np.ndarray,
    x_sa: np.ndarray,
    q_is_c3: np.ndarray,
    q_w_arb: np.ndarray,
    q_folds: np.ndarray,
    disjoint_pairs: Sequence[tuple[int, Sequence[int]]],
    *,
    min_train_queries: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly non-overlapping OOF `(p_abs, sa_logit)` with ZERO in-sample fallback.

    Each `(eval_fold, meta_train_folds)` pair must satisfy `eval_fold not in meta_train_folds`
    AND `meta_train_folds` must only contain folds whose upstream base-booster predictions never
    used `eval_fold`. Any fold that cannot be fit (too few queries or single class) remains at
    exact neutral `(0.5, 0.0)` — never falling back to an in-sample model!
    """
    nq = len(q_folds)
    p_abs = np.full(nq, 0.5, dtype=np.float64)
    sa_logit = np.zeros(nq, dtype=np.float64)
    for f_eval, f_train_list in disjoint_pairs:
        if f_eval in f_train_list:
            raise ValueError(f"[_compute_disjoint_oof_meta_preds] In-sample fold overlap: {f_eval} in {f_train_list}")
        if not f_train_list:
            continue
        m_tr = np.isin(q_folds, list(f_train_list))
        m_va = q_folds == int(f_eval)
        if int(m_tr.sum()) < int(min_train_queries) or not bool(m_va.any()):
            continue
        y_tr = q_is_c3[m_tr]
        if float(y_tr.sum()) < 1.0 or float(len(y_tr) - y_tr.sum()) < 1.0:
            continue
        da_m = fit_regularized_logistic(x_da[m_tr], y_tr, DB_ABSENT_FEATURE_NAMES, sample_weight=q_w_arb[m_tr], l2=0.10)
        sa_m = fit_regularized_logistic(x_sa[m_tr], y_tr, SA_ARBITER_FEATURE_NAMES, sample_weight=q_w_arb[m_tr], l2=0.10)
        p_abs[m_va] = da_m.predict_proba(x_da[m_va])
        sa_logit[m_va] = sa_m.predict_logit(x_sa[m_va])
    return p_abs, sa_logit


def train_exact_key_fold(
    feats: CleanSlimFeatures,
    w1_owners: pl.DataFrame,
    fold_ids: np.ndarray,
    val_fold: int,
    cfg: ExactKeyIssuerConfig,
    *,
    workers: int = 4,
    seed: int = 20261206,
    precomputed_base_fold: CleanSlimFoldModel | None = None,
    precomputed_oof_preds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[ExactKeyFoldModel, dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Train one outer fold of Issuer v3.1 with strictly nested OOF base predictions."""
    import lightgbm as lgb

    from casmi.specworld.clean_slim_issuer import _build_lgb_rank_dataset

    if precomputed_base_fold is not None:
        base_fm = precomputed_base_fold
        base_log: dict[str, Any] = {"fold": val_fold, "reused_base": True}
    else:
        base_fm, base_log = train_clean_slim_fold(
            feats,
            w1_owners,
            fold_ids,
            val_fold=val_fold,
            cfg=cfg.base_cfg,
            workers=workers,
            seed=seed,
        )

    q_to_fold = dict(zip(w1_owners["qid"].to_list(), fold_ids.tolist(), strict=True))
    q_to_truth = dict(zip(w1_owners["qid"].to_list(), w1_owners["truth_key"].to_list(), strict=True))
    q_to_cls = dict(zip(w1_owners["qid"].to_list(), w1_owners["cls"].to_list(), strict=True))
    q_to_pool = dict(zip(w1_owners["qid"].to_list(), w1_owners["pool"].to_list(), strict=True))

    row_folds = np.array([q_to_fold.get(int(q), -1) for q in feats.qids], dtype=np.int32)
    q_folds = np.array([q_to_fold.get(int(q), -1) for q in feats.unique_qids], dtype=np.int32)
    row_y = np.array(
        [1 if q_to_truth.get(int(q), "") == mk else 0 for q, mk in zip(feats.qids.tolist(), feats.metric_keys, strict=True)],
        dtype=np.int32,
    )

    # Fit domain-stable `base4_only` FitGateV2Model strictly on W1 training folds (ZERO val_fold leakage!)
    m_tr_all = (row_folds != val_fold) & (row_folds >= 0)
    q_tr_m = (q_folds != val_fold) & (q_folds >= 0)
    if cfg.use_base4_fit_gate:
        fg_v31: FitGateV2Model | None = _fit_base4_fit_gate(
            feats,
            m_tr_all & feats.is_db,
            q_tr_m,
            m_tr_all & feats.is_db & (row_y == 0),
            cfg.base_cfg,
            seed=seed + val_fold,
            ctrl_q_lo=cfg.fg_ctrl_q_lo,
        )
    else:
        fg_v31 = base_fm.fit_gate_model if isinstance(base_fm.fit_gate_model, FitGateV2Model) else None

    def _fit_fixed(
        x: np.ndarray,
        mask: np.ndarray,
        fnames: Sequence[str],
        num_leaves: int,
        min_child: int,
        colsample: float,
        n_rounds: int,
        s: int,
        *,
        lr: float = 0.05,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
    ) -> lgb.Booster:
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "learning_rate": lr,
            "num_leaves": num_leaves,
            "min_child_samples": min_child,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": colsample,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "n_jobs": workers,
            "verbose": -1,
            "seed": s,
        }
        ds = _build_lgb_rank_dataset(x[mask], row_y[mask], feats.qids[mask], row_w[mask], fnames)
        return lgb.train(params, ds, num_boost_round=n_rounds)

    row_w = np.array([2.5 if q_to_pool.get(int(q)) == "np" else 1.0 for q in feats.qids], dtype=np.float64)
    row_is_db_q = np.array([q_to_cls.get(int(q)) in ("C1", "C2") for q in feats.qids], dtype=np.bool_)
    tr_folds = [f for f in range(5) if f != val_fold]

    if precomputed_oof_preds is not None:
        u_phys_oof, u_full_oof, u_nd_oof = precomputed_oof_preds
    else:
        half_a = set(tr_folds[:2])
        half_b = set(tr_folds[2:])
        u_phys_oof = np.zeros(len(feats.qids), dtype=np.float64)
        u_full_oof = np.zeros(len(feats.qids), dtype=np.float64)
        u_nd_oof = np.zeros(len(feats.qids), dtype=np.float64)

        # Fixed deterministic boosting rounds (never read early-stopped `base_log` counts from inner fold!)
        it_phys = int(cfg.oof_it_phys)
        it_full = int(cfg.oof_it_full)
        it_nd = int(cfg.oof_it_nd)
        for hi, (tr_set, va_set) in enumerate(((half_a, half_b), (half_b, half_a))):
            m_htr = np.isin(row_folds, list(tr_set))
            m_hva = np.isin(row_folds, list(va_set))
            bp = _fit_fixed(feats.x_phys, m_htr & feats.is_db & row_is_db_q, feats.phys_feat_names, 11, 80, 0.80, it_phys, seed + val_fold * 40 + hi * 3 + 1, reg_lambda=10.0)
            bf = _fit_fixed(feats.x_full, m_htr & feats.is_db & row_is_db_q, feats.full_feat_names, 15, 60, 0.65, it_full, seed + val_fold * 40 + hi * 3 + 2, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
            bn = _fit_fixed(feats.x_nondb_sa, m_htr & feats.is_stagea, feats.nondb_feat_names, 31, 35, 0.75, it_nd, seed + val_fold * 40 + hi * 3 + 3)
            u_phys_oof[m_hva] = bp.predict(feats.x_phys[m_hva])
            u_full_oof[m_hva] = bf.predict(feats.x_full[m_hva])
            u_nd_oof[m_hva] = bn.predict(feats.x_nondb_sa[m_hva])

    sg_phys_cons, sg_phys_c1_safe, has_sg_anchor = _compute_sg_phys_anchors(feats, cfg.base_cfg.extra_physics_cols)
    u_phys_oof_anc = (0.15 * u_phys_oof + 0.85 * sg_phys_cons) if has_sg_anchor else u_phys_oof
    u_phys_c1 = sg_phys_c1_safe if has_sg_anchor else u_phys_oof_anc

    active_fg = fg_v31 if fg_v31 is not None else base_fm.fit_gate_model
    j_row = _row_abs_fit_j(feats, [active_fg])
    if isinstance(active_fg, FitGateV2Model):
        _, fg_eff_all = active_fg.predict_fg_eff(feats)
    else:
        fg_eff_all = np.ones(len(feats.unique_qids), dtype=np.float64)

    # Strict 3-way disjoint OOF meta-predictions for `db_absent_model` and `sa_arbiter_model`
    # with ZERO in-sample fallback and ZERO cross-fold upstream booster overlap:
    #   - Base OOF predictions `u_*_oof` on `half_a` (`tr_folds[:2]`) were produced by boosters
    #     trained strictly on `half_b` (`tr_folds[2:]`), and vice versa.
    #   - Therefore, for each `f_ex in half_a`, fitting meta models strictly on `half_a \ {f_ex}`
    #     guarantees three pairwise-disjoint fold sets: `{f_ex}`, `half_a \ {f_ex}`, and `half_b`!
    #   - Any fold that cannot be fit stays at exact neutral `(0.5, 0.0)` (NEVER in-sample `base_fm`).
    #   - Only held-out `val_fold` (never seen by `base_fm`) uses `base_fm`.
    q_is_c3 = np.array([1.0 if q_to_cls.get(int(q)) == "C3" else 0.0 for q in feats.unique_qids], dtype=np.float64)
    q_w_arb = np.array([2.0 if q_to_pool.get(int(q)) == "np" else 1.0 for q in feats.unique_qids], dtype=np.float64)
    x_da_all, x_sa_all = build_query_arbiter_features(feats, u_phys_oof_anc, u_full_oof, u_nd_oof)
    outer_half_a = list(tr_folds[:2])
    outer_half_b = list(tr_folds[2:])
    outer_disjoint_pairs: list[tuple[int, list[int]]] = [
        (f_ex, [f for f in outer_half_a if f != f_ex]) for f_ex in outer_half_a
    ] + [
        (f_ex, [f for f in outer_half_b if f != f_ex]) for f_ex in outer_half_b
    ]
    p_abs_all, sa_logit_all = _compute_disjoint_oof_meta_preds(
        x_da_all, x_sa_all, q_is_c3, q_w_arb, q_folds, outer_disjoint_pairs
    )
    m_q_val = q_folds == val_fold
    if bool(m_q_val.any()):
        p_abs_all[m_q_val] = base_fm.db_absent_model.predict_proba(x_da_all[m_q_val])
        sa_logit_all[m_q_val] = _sa_arbiter_logits(feats, u_phys_oof_anc, u_full_oof, u_nd_oof, [base_fm])[m_q_val]

    # Fit strictly leak-free leave-one-fold-out C1xPhysics Joint Models on booster-free pure-physics
    # slates (ZERO label-trained booster dependence in finalist construction, ZERO in-sample fallback!):
    u_phys_zero_label = sg_phys_c1_safe if has_sg_anchor else feats.phys_consensus
    raw_slates_for_c1 = build_query_finalist_slates(
        feats,
        u_phys_zero_label,
        u_phys_zero_label,
        u_phys_zero_label,
        np.zeros(len(feats.qids), dtype=np.float64),
        np.ones(len(feats.unique_qids), dtype=np.float64),
        np.zeros(len(feats.unique_qids), dtype=np.float64),
        np.zeros(len(feats.unique_qids), dtype=np.float64),
        cfg,
        u_phys_c1_safe=u_phys_zero_label,
    )
    sl_tr_all = [sl for sl, qf in zip(raw_slates_for_c1, q_folds.tolist(), strict=True) if qf != val_fold and qf >= 0]
    c1_joint_model = fit_c1_joint_model(sl_tr_all, q_to_truth, l2=cfg.c1_joint_l2) if cfg.use_continuous_c1 else None
    c1_m_excl: dict[int, RegularizedLogisticModel | None] = {}
    for f_ex in tr_folds:
        sl_ex = [
            sl
            for sl, qf in zip(raw_slates_for_c1, q_folds.tolist(), strict=True)
            if qf != val_fold and qf != f_ex and qf >= 0
        ]
        c1_m_excl[f_ex] = fit_c1_joint_model(sl_ex, q_to_truth, l2=cfg.c1_joint_l2) if cfg.use_continuous_c1 else None
    c1_oof_by_qid: dict[int, Sequence[RegularizedLogisticModel]] = {}
    for sl, qf in zip(raw_slates_for_c1, q_folds.tolist(), strict=True):
        if qf in c1_m_excl:
            mdl_f = c1_m_excl[qf]
            c1_oof_by_qid[sl.qid] = [mdl_f] if mdl_f is not None else ()
        elif qf == val_fold:
            c1_oof_by_qid[sl.qid] = [c1_joint_model] if c1_joint_model is not None else ()
        else:
            c1_oof_by_qid[sl.qid] = ()

    all_slates = build_query_finalist_slates(
        feats,
        u_phys_oof_anc,
        u_full_oof,
        u_nd_oof,
        j_row,
        fg_eff_all,
        p_abs_all,
        sa_logit_all,
        cfg,
        u_phys_c1_safe=u_phys_c1,
        c1_models_by_qid=c1_oof_by_qid,
    )

    def _q_weight(sl: QueryFinalistSlate) -> float:
        cls = q_to_cls.get(sl.qid, "C2")
        pool = q_to_pool.get(sl.qid, "lib")
        w = cfg.db_cls_upweight if cls in ("C1", "C2") else 1.0
        if pool == "np":
            w *= cfg.np_upweight
        if sl.has_disagree:
            w *= cfg.disagree_upweight
        return w

    tr_slates = [sl for sl, qf in zip(all_slates, q_folds.tolist(), strict=True) if qf != val_fold and qf >= 0]
    tr_weights = [_q_weight(sl) for sl in tr_slates]

    # Strictly 3-fold isolated nested inner calibration on `inner_fold = (val_fold + 1) % 5`:
    # ZERO `inner_fold` rows or labels ever enter ANY base booster, FitGateV2, db_absent,
    # sa_arbiter, or candidate exact-key model used to score `inner_fold`!
    inner_fold = (val_fold + 1) % 5
    tr_in_folds = [f for f in tr_folds if f != inner_fold]
    q_in_m = q_folds == inner_fold
    q_tr_in_m = (q_folds != val_fold) & (q_folds != inner_fold) & (q_folds >= 0)
    m_tr_in = (row_folds != val_fold) & (row_folds != inner_fold) & (row_folds >= 0)
    m_va_in = row_folds == inner_fold

    best_l2_mlp = cfg.l2_mlp
    best_shift = 0.0
    best_inner_mrr = -1.0
    if int(q_tr_in_m.sum()) >= 20 and int(q_in_m.sum()) >= 10 and len(tr_in_folds) >= 2:
        cal_it_phys, cal_it_full, cal_it_nd = int(cfg.oof_it_phys), int(cfg.oof_it_full), int(cfg.oof_it_nd)
        u_phys_cal = np.zeros(len(feats.qids), dtype=np.float64)
        u_full_cal = np.zeros(len(feats.qids), dtype=np.float64)
        u_nd_cal = np.zeros(len(feats.qids), dtype=np.float64)
        in_a = {tr_in_folds[0]}
        in_b = set(tr_in_folds[1:])
        for ci, (tr_set, va_set) in enumerate(((in_a, in_b), (in_b, in_a))):
            m_ctr = np.isin(row_folds, list(tr_set))
            m_cva = np.isin(row_folds, list(va_set))
            bpc = _fit_fixed(feats.x_phys, m_ctr & feats.is_db & row_is_db_q, feats.phys_feat_names, 11, 80, 0.80, cal_it_phys, seed + val_fold * 60 + ci * 3 + 1, reg_lambda=10.0)
            bfc = _fit_fixed(feats.x_full, m_ctr & feats.is_db & row_is_db_q, feats.full_feat_names, 15, 60, 0.65, cal_it_full, seed + val_fold * 60 + ci * 3 + 2, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
            bnc = _fit_fixed(feats.x_nondb_sa, m_ctr & feats.is_stagea, feats.nondb_feat_names, 31, 35, 0.75, cal_it_nd, seed + val_fold * 60 + ci * 3 + 3)
            u_phys_cal[m_cva] = bpc.predict(feats.x_phys[m_cva])
            u_full_cal[m_cva] = bfc.predict(feats.x_full[m_cva])
            u_nd_cal[m_cva] = bnc.predict(feats.x_nondb_sa[m_cva])
        bp_in = _fit_fixed(feats.x_phys, m_tr_in & feats.is_db & row_is_db_q, feats.phys_feat_names, 11, 80, 0.80, cal_it_phys, seed + val_fold * 60 + 7, reg_lambda=10.0)
        bf_in = _fit_fixed(feats.x_full, m_tr_in & feats.is_db & row_is_db_q, feats.full_feat_names, 15, 60, 0.65, cal_it_full, seed + val_fold * 60 + 8, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
        bn_in = _fit_fixed(feats.x_nondb_sa, m_tr_in & feats.is_stagea, feats.nondb_feat_names, 31, 35, 0.75, cal_it_nd, seed + val_fold * 60 + 9)
        u_phys_cal[m_va_in] = bp_in.predict(feats.x_phys[m_va_in])
        u_full_cal[m_va_in] = bf_in.predict(feats.x_full[m_va_in])
        u_nd_cal[m_va_in] = bn_in.predict(feats.x_nondb_sa[m_va_in])

        u_phys_cal_anc = (0.15 * u_phys_cal + 0.85 * sg_phys_cons) if has_sg_anchor else u_phys_cal
        u_phys_cal_c1 = sg_phys_c1_safe if has_sg_anchor else u_phys_cal_anc

        fg_cal = _fit_base4_fit_gate(
            feats,
            m_tr_in & feats.is_db,
            q_tr_in_m,
            m_tr_in & feats.is_db & (row_y == 0),
            cfg.base_cfg,
            seed=seed + val_fold * 60 + 11,
            ctrl_q_lo=cfg.fg_ctrl_q_lo,
        )
        j_row_cal = _row_abs_fit_j(feats, [fg_cal])
        _, fg_eff_cal = fg_cal.predict_fg_eff(feats)

        x_da_cal, x_sa_cal = build_query_arbiter_features(feats, u_phys_cal_anc, u_full_cal, u_nd_cal)
        # Strict 3-way disjoint OOF within `tr_in_folds` (ZERO in-sample fallback, ZERO booster overlap!):
        # `in_b` (`tr_in_folds[1:]`) predictions came strictly from boosters trained on `in_a` (`{tr_in_folds[0]}`),
        # so peers within `in_b` are 3-way disjoint; `tr_in_folds[0]` stays neutral `(0.5, 0.0)`.
        # Held-out `inner_fold` (`q_in_m`) is scored by `db_abs_cal`/`sa_arb_cal` trained strictly on `tr_in_folds`.
        in_b_list = list(tr_in_folds[1:])
        inner_disjoint_pairs: list[tuple[int, list[int]]] = [
            (f_ex, [f for f in in_b_list if f != f_ex]) for f_ex in in_b_list
        ]
        p_abs_cal, sa_logit_cal = _compute_disjoint_oof_meta_preds(
            x_da_cal, x_sa_cal, q_is_c3, q_w_arb, q_folds, inner_disjoint_pairs
        )
        y_cal_tr = q_is_c3[q_tr_in_m]
        if bool(q_in_m.any()) and int(q_tr_in_m.sum()) >= 10 and float(y_cal_tr.sum()) >= 1.0 and float(len(y_cal_tr) - y_cal_tr.sum()) >= 1.0:
            db_abs_cal = fit_regularized_logistic(
                x_da_cal[q_tr_in_m], y_cal_tr, DB_ABSENT_FEATURE_NAMES, sample_weight=q_w_arb[q_tr_in_m], l2=0.10
            )
            sa_arb_cal = fit_regularized_logistic(
                x_sa_cal[q_tr_in_m], y_cal_tr, SA_ARBITER_FEATURE_NAMES, sample_weight=q_w_arb[q_tr_in_m], l2=0.10
            )
            p_abs_cal[q_in_m] = db_abs_cal.predict_proba(x_da_cal[q_in_m])
            sa_logit_cal[q_in_m] = sa_arb_cal.predict_logit(x_sa_cal[q_in_m])

        # Strictly 3-fold isolated leave-one-fold-out C1JointModel on booster-free pure-physics slates:
        # ZERO inner_fold or val_fold labels, ZERO booster coupling, and fail-closed neutral 0.0 on empty fit!
        cal_sl_in_all = [
            sl
            for sl, qf in zip(raw_slates_for_c1, q_folds.tolist(), strict=True)
            if qf != val_fold and qf != inner_fold and qf >= 0
        ]
        c1_cal_va = fit_c1_joint_model(cal_sl_in_all, q_to_truth, l2=cfg.c1_joint_l2) if cfg.use_continuous_c1 else None
        c1_cal_excl: dict[int, RegularizedLogisticModel | None] = {}
        for f_ex in tr_in_folds:
            sl_ex = [
                sl
                for sl, qf in zip(raw_slates_for_c1, q_folds.tolist(), strict=True)
                if qf != val_fold and qf != inner_fold and qf != f_ex and qf >= 0
            ]
            c1_cal_excl[f_ex] = fit_c1_joint_model(sl_ex, q_to_truth, l2=cfg.c1_joint_l2) if cfg.use_continuous_c1 else None
        c1_cal_by_qid: dict[int, Sequence[RegularizedLogisticModel]] = {}
        for sl, qf in zip(raw_slates_for_c1, q_folds.tolist(), strict=True):
            if qf in c1_cal_excl:
                mdl_f = c1_cal_excl[qf]
                c1_cal_by_qid[sl.qid] = [mdl_f] if mdl_f is not None else ()
            elif qf == inner_fold:
                c1_cal_by_qid[sl.qid] = [c1_cal_va] if c1_cal_va is not None else ()
            else:
                c1_cal_by_qid[sl.qid] = ()

        cal_slates = build_query_finalist_slates(
            feats,
            u_phys_cal_anc,
            u_full_cal,
            u_nd_cal,
            j_row_cal,
            fg_eff_cal,
            p_abs_cal,
            sa_logit_cal,
            cfg,
            u_phys_c1_safe=u_phys_cal_c1,
            c1_models_by_qid=c1_cal_by_qid,
        )
        in_tr_sl = [sl for sl, qf in zip(cal_slates, q_folds.tolist(), strict=True) if qf != val_fold and qf != inner_fold and qf >= 0]
        in_tr_w = [_q_weight(sl) for sl in in_tr_sl]
        in_va_sl = [sl for sl, qf in zip(cal_slates, q_folds.tolist(), strict=True) if qf == inner_fold]

        for cand_l2m in (120.0, 240.0, 480.0):
            m_cand = fit_unified_exact_key_model(
                in_tr_sl,
                q_to_truth,
                in_tr_w,
                l2_fin=cfg.l2_fin,
                l2_mlp=cand_l2m,
                l2_out=cfg.l2_out,
                mlp_hidden=cfg.mlp_hidden,
                seed=seed + val_fold * 100 + 7,
            )
            for cand_sh in (-0.9, -0.6, -0.4, -0.2):
                sc_in = _eval_exact_key_inner_mrr(
                    in_va_sl,
                    m_cand,
                    q_to_truth,
                    q_to_cls,
                    q_to_pool,
                    nondb_shift=cand_sh,
                    r1_nd_phys_floor=cfg.r1_nd_phys_floor,
                    r1_nd_jdiff_floor=cfg.r1_nd_jdiff_floor,
                )
                if sc_in > best_inner_mrr:
                    best_inner_mrr = sc_in
                    best_l2_mlp = cand_l2m
                    best_shift = cand_sh

    ek_model = fit_unified_exact_key_model(
        tr_slates,
        q_to_truth,
        tr_weights,
        l2_fin=cfg.l2_fin,
        l2_mlp=best_l2_mlp,
        l2_out=cfg.l2_out,
        mlp_hidden=cfg.mlp_hidden,
        nondb_logit_shift=best_shift,
        seed=seed + val_fold * 100 + 13,
    )
    fm = ExactKeyFoldModel(
        fold=val_fold,
        base_fold=base_fm,
        exact_key_model=ek_model,
        fit_gate_v31=fg_v31,
        c1_joint_model=c1_joint_model,
    )
    log = {
        **base_log,
        "ek_best_l2": best_l2_mlp,
        "ek_nondb_shift": round(best_shift, 3),
        "ek_inner_mrr": round(best_inner_mrr, 5),
        "ek_n_tr_queries": len(tr_slates),
        "ek_out_bias": round(ek_model.out_bias, 4),
        "ek_mlp_w2_norm": round(float(np.linalg.norm(ek_model.mlp_w2)), 4),
    }
    return fm, log, (u_phys_oof, u_full_oof, u_nd_oof)


# ---------------------------------------------------------------------------
# Ensemble Issuer v3.1 (`UnifiedExactKeyIssuer`)
# ---------------------------------------------------------------------------


class UnifiedExactKeyIssuer:
    """Issuer v3.1: Unified Exact-Key Finalist Posterior across ALL Routes (1..5 fold ensemble)."""

    def __init__(self, cfg: ExactKeyIssuerConfig, folds: Sequence[ExactKeyFoldModel]) -> None:
        if not folds:
            raise ValueError("UnifiedExactKeyIssuer requires at least one fold model.")
        self.cfg = cfg
        self.folds = list(folds)
        self.base_issuer = CleanSlimStackIssuer(cfg.base_cfg, [fm.base_fold for fm in self.folds])

    def predict_components(self, feats: CleanSlimFeatures) -> dict[str, np.ndarray]:
        comp = self.base_issuer.predict_components(feats)
        v31_fgs = [fm.fit_gate_v31 for fm in self.folds if fm.fit_gate_v31 is not None]
        if v31_fgs:
            fg_raw, fg_eff = _predict_ensemble_fit_gate(feats, v31_fgs)
            comp = dict(comp)
            comp["fit_gate"] = fg_raw
            comp["fg_eff"] = fg_eff
        return comp

    def issue_top25(
        self,
        df: pl.DataFrame,
        *,
        k: int = 25,
        physics_only: bool = False,
        extra_physics_parquets: Sequence[Path | str] | None = None,
        isodiff_parquets: Sequence[Path | str] | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        need_e2e_eq = self.cfg.base_cfg.e2e_eq_mode != "none"
        df_in = df
        if need_e2e_eq:
            verify_e2e_eq_parquet_paths(extra_physics_parquets, require_e2e_eq=True)
            inline_e2e = [c for c in _E2E_EQ_SCORE_COLS if c in df_in.columns]
            if inline_e2e:
                df_in = df_in.drop(inline_e2e)
        if extra_physics_parquets and (
            self.cfg.base_cfg.extra_physics_cols or self.cfg.base_cfg.substitute_fwd6v2 or need_e2e_eq
        ):
            df_use, _ = attach_extra_physics_parquets(
                df_in,
                extra_physics_parquets=extra_physics_parquets,
                slim_engines=self.cfg.base_cfg.slim_engines,
                allowed_cols=self.cfg.base_cfg.extra_physics_cols,
                substitute_fwd6v2=self.cfg.base_cfg.substitute_fwd6v2,
                e2e_eq_mode=self.cfg.base_cfg.e2e_eq_mode,
            )
        else:
            df_use = df_in
            if self.cfg.base_cfg.substitute_fwd6v2:
                df_use = _apply_fwd6v2_substitution(df_use, context="issue_top25")
            if need_e2e_eq:
                df_use = _apply_e2e_eq(df_use, mode=self.cfg.base_cfg.e2e_eq_mode, context="issue_top25")
        if self.cfg.require_isodiff_provenance:
            if not isodiff_parquets:
                raise ValueError(
                    "[isodiff] FAIL-CLOSED: require_isodiff_provenance=True requires verified isodiff_parquets in issue_top25()!"
                )
            inline_iso = [c for c in ISODIFF_FINALIST_COLS if c in df_use.columns]
            if inline_iso:
                df_use = df_use.drop(inline_iso)
            df_use = attach_isodiff_parquets(df_use, isodiff_parquets, verify_provenance=True)
        elif isodiff_parquets:
            df_use = attach_isodiff_parquets(df_use, isodiff_parquets, verify_provenance=False)
        feats = extract_clean_slim_features(
            df_use,
            slim_engines=self.cfg.base_cfg.slim_engines,
            extra_physics_cols=self.cfg.base_cfg.extra_physics_cols,
            c1_gate_thr=self.cfg.base_cfg.c1_t2_thr,
            c1_hi_thr=self.cfg.base_cfg.c1_hi_thr,
            c1_min_peaks=self.cfg.base_cfg.c1_min_peaks,
            c1_in_u_full=self.cfg.base_cfg.c1_in_u_full,
        )
        comp = self.predict_components(feats)
        return self.issue_top25_from_components(feats, comp, k=k, physics_only=physics_only)

    def issue_top25_from_components(
        self,
        feats: CleanSlimFeatures,
        comp: Mapping[str, np.ndarray],
        *,
        k: int = 25,
        physics_only: bool = False,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        """Issue Top-`k` exact keys using Unified Exact-Key Finalist Posterior + OUTSIDE_FINALISTS."""
        n = len(feats.qids)
        nq = len(feats.unique_qids)
        if self.cfg.require_isodiff_provenance and n > 0 and (
            feats.isodiff_gate is None or not bool((feats.isodiff_gate > 0.0).any())
        ):
            raise ValueError(
                "[issue_top25_from_components] FAIL-CLOSED: issuer bundle requires active IsoDiff-v3 evidence "
                "(require_isodiff_provenance=True), but feats has 0 active isodiff_gate > 0 rows!"
            )
        row_scores = np.full(n, -1e9, dtype=np.float64)

        u_phys = comp["u_phys"]
        u_phys_c1 = comp.get("u_phys_c1_safe", u_phys)
        u_full = comp["u_full"]
        u_nd_sa = comp["u_nondb_sa"]
        fg_raw = comp["fit_gate"]
        fg_eff = comp["fg_eff"]
        p_abs_db = comp["p_absent_db"]
        base_cfg = self.cfg.base_cfg

        # Apply prior_trust conflict guard + strict C1 physics veto to u_full ONCE before finalist construction
        u_full_vetoed = u_full.astype(np.float64).copy()
        pt_arr = comp.get("prior_trust")
        for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
            idx = feats.q_order[b:e]
            is_db_q = feats.is_db[idx]
            if bool(is_db_q.any()):
                db_idx = idx[is_db_q]
                if self.cfg.apply_query_prior_trust and pt_arr is not None:
                    pt_q = float(pt_arr[qi])
                    if pt_q < 1.0:
                        u_full_vetoed[db_idx] = u_phys[db_idx] + pt_q * (u_full_vetoed[db_idx] - u_phys[db_idx])
                best_c1_p = float(np.max(u_phys_c1[db_idx]))
                pg = np.maximum(0.0, best_c1_p - u_phys_c1[db_idx])
                veto = (feats.c1_verified_hi[db_idx] | feats.c1_verified_t2[db_idx]) & (pg > base_cfg.c1_veto_revert_gap)
                if veto.any():
                    u_full_vetoed[db_idx[veto]] = u_phys[db_idx[veto]]

        fg_models = [fm.fit_gate_v31 if fm.fit_gate_v31 is not None else fm.base_fold.fit_gate_model for fm in self.folds]
        c1_models = [fm.c1_joint_model for fm in self.folds if fm.c1_joint_model is not None]
        j_row = _row_abs_fit_j(feats, fg_models)
        sa_logit = _sa_arbiter_logits(feats, u_phys, u_full, u_nd_sa, [fm.base_fold for fm in self.folds])
        slates = build_query_finalist_slates(
            feats,
            u_phys,
            u_full_vetoed,
            u_nd_sa,
            j_row,
            fg_eff,
            p_abs_db,
            sa_logit,
            self.cfg,
            u_phys_c1_safe=u_phys_c1,
            c1_joint_models=c1_models if c1_models else None,
        )

        out_qids: list[int] = []
        out_ranks: list[int] = []
        out_mkeys: list[str] = []
        out_smis: list[str] = []
        out_scores: list[float] = []
        out_is_db: list[bool] = []
        out_is_p2: list[bool] = []
        out_c1_prom: list[bool] = []
        qs_rows: list[dict[str, Any]] = []

        c1_promoted_queries = 0
        c1_boosted_r1_queries = 0
        p2_eligible_queries = 0
        p2_entered_top25 = 0
        sa_nd_r1_queries = 0
        p2_r1_queries = 0
        inv_m = 1.0 / float(len(self.folds))

        for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
            qid = int(feats.unique_qids[qi])
            idx = feats.q_order[b:e]
            nv = len(idx)
            if nv == 0:
                continue

            sl = slates[qi]
            is_db_q = feats.is_db[idx]
            is_sa_q = feats.is_stagea[idx]
            is_nd_sa_q = (~is_db_q) & is_sa_q
            is_p2_q = feats.is_pass2[idx]
            hcp_q = feats.has_core_phys[idx]

            fg_q = float(fg_raw[qi])
            fge_q = float(fg_eff[qi])
            p_ab_q = float(np.clip(p_abs_db[qi], 1e-4, 0.995))
            has_db = bool(is_db_q.any())
            has_nd_sa = bool(is_nd_sa_q.any())

            # Continuous C1xPhysics joint posterior support (replaces brittle hard 0.65/0.85 step-function)
            c1_key_prob: dict[str, float] = {}
            if sl.keys and sl.c1_joint_prob_fin is not None and (not physics_only) and (fge_q > 0.0):
                for k_s, p_c1 in zip(sl.keys, sl.c1_joint_prob_fin.tolist(), strict=True):
                    if p_c1 > 0.0:
                        c1_key_prob[k_s] = float(p_c1)
            c1_hi_q = np.array(
                [bool(is_db_q[j_i]) and c1_key_prob.get(feats.metric_keys[int(idx[j_i])], 0.0) >= 0.50 for j_i in range(nv)],
                dtype=np.bool_,
            )
            has_c1_hi = bool(c1_hi_q.any())

            # Pass-2 pure-physics score (identical to v2.3)
            p2_fwd6_margin = np.full(nv, -4.0, dtype=np.float64)
            s_p2_q = np.full(nv, -1e6, dtype=np.float64)
            if is_p2_q.any():
                p2_lce = feats.raw_fwd6_lce[idx]
                p2_expl = feats.raw_fwd6_expl[idx]
                p2_fh = feats.fh_logp_rel[idx]
                p2_ana = feats.raw_ana_lib[idx]
                p2_rb = feats.p2_route_bonus[idx]

                # Canonical metric_key deduplication BEFORE Pass-2 standardization (0.0 ULP duplicate invariant!)
                p2_fin = is_p2_q & np.isfinite(p2_lce)
                if p2_fin.any():
                    _, uniq_lce = _dedup_by_key_max(
                        p2_lce[p2_fin], [feats.metric_keys[int(r)] for r in idx[p2_fin]]
                    )
                    mu_l = float(np.mean(uniq_lce))
                    sd_l = max(float(np.std(uniq_lce)), 1.00)
                    z_lce = np.where(np.isfinite(p2_lce), np.clip((p2_lce - mu_l) / sd_l, -4.5, 4.5), -3.5)
                else:
                    z_lce = np.full(nv, -3.5, dtype=np.float64)
                e_fin = is_p2_q & np.isfinite(p2_expl)
                if e_fin.any():
                    _, uniq_expl = _dedup_by_key_max(
                        p2_expl[e_fin], [feats.metric_keys[int(r)] for r in idx[e_fin]]
                    )
                    mu_e = float(np.mean(uniq_expl))
                    sd_e = max(float(np.std(uniq_expl)), 0.10)
                    z_expl = np.where(np.isfinite(p2_expl), np.clip((p2_expl - mu_e) / sd_e, -4.0, 4.0), 0.0)
                else:
                    z_expl = np.zeros(nv, dtype=np.float64)
                a_fin = is_p2_q & np.isfinite(p2_ana) & (p2_ana > 0.0)
                if a_fin.any():
                    _, uniq_ana = _dedup_by_key_max(
                        p2_ana[a_fin], [feats.metric_keys[int(r)] for r in idx[a_fin]]
                    )
                    mu_a = float(np.mean(uniq_ana))
                    sd_a = max(float(np.std(uniq_ana)), 0.12)
                    z_ana = np.where(np.isfinite(p2_ana), np.clip((p2_ana - mu_a) / sd_a, -3.0, 4.0), 0.0)
                else:
                    z_ana = np.zeros(nv, dtype=np.float64)
                s_p2_q = z_lce + 0.55 * z_expl + 0.45 * p2_fh + 1.15 * z_ana + p2_rb

                if has_db:
                    db_rows_q = idx[is_db_q]
                    db_lce = feats.raw_fwd6_lce[db_rows_q]
                    fin_m = np.isfinite(db_lce)
                    if fin_m.any():
                        _, db_lce_uniq = _dedup_by_key_max(
                            db_lce[fin_m],
                            [feats.metric_keys[int(r)] for r in db_rows_q[fin_m]],
                        )
                        db_max_lce = float(np.max(db_lce_uniq))
                        db_sd_lce = max(float(np.std(db_lce_uniq)), 1.50)
                        p2_fwd6_margin = np.where(
                            np.isfinite(p2_lce),
                            np.clip((p2_lce - db_max_lce) / db_sd_lce, -6.0, 6.0),
                            -4.0,
                        )
                else:
                    p2_fwd6_margin = np.where(np.isfinite(p2_lce), 1.0, -4.0)

            if has_db:
                p2_elig = (
                    is_p2_q
                    & hcp_q
                    & (not has_c1_hi)
                    & ((p_ab_q >= base_cfg.p2_open_thr) | (p2_fwd6_margin >= base_cfg.p2_phys_margin_thr))
                )
            else:
                p2_elig = is_p2_q & hcp_q
            if bool(p2_elig.any()):
                p2_eligible_queries += 1

            lk = np.full(nv, -1e6, dtype=np.float64)
            p_outside_q = 0.0

            if physics_only or (has_db and fge_q == 0.0):
                # Algebraic 0.0 ULP pure-physics SwapGuard path!
                if has_db:
                    lk[is_db_q] = u_phys[idx[is_db_q]]
                    if (not physics_only) and p2_elig.any():
                        db_p_max = float(np.max(lk[is_db_q]))
                        p2_sc = db_p_max + p2_fwd6_margin[p2_elig]
                        lk[p2_elig] = np.where(p2_fwd6_margin[p2_elig] > 1.25, p2_sc, np.minimum(p2_sc, db_p_max - 1e-3))
                else:
                    if has_nd_sa:
                        lk[is_nd_sa_q] = u_phys[idx[is_nd_sa_q]]
                    if p2_elig.any():
                        lk[p2_elig] = s_p2_q[p2_elig]
            else:
                if sl.keys:
                    # Average raw fold logits in log-space BEFORE ONE joint log-softmax over
                    # `{F_q, OUTSIDE_FINALISTS}` so 5-fold relative DB log-odds are strictly
                    # invariant to `0 < fg_eff <= 1.0` (exact probability conservation preserved!).
                    m_fin = len(sl.keys)
                    z_fin_acc = np.zeros(m_fin, dtype=np.float64)
                    z_out_acc = 0.0
                    for fm in self.folds:
                        zf, zo = fm.exact_key_model.predict_query_logits(
                            sl.x_fin,
                            sl.x_out,
                            x_mlp=sl.x_mlp,
                            fg_eff=sl.fg_eff,
                            is_db_fin=sl.is_db_fin,
                        )
                        z_fin_acc += zf * inv_m
                        z_out_acc += zo * inv_m
                    all_z = np.empty(m_fin + 1, dtype=np.float64)
                    all_z[:m_fin] = z_fin_acc
                    all_z[m_fin] = z_out_acc
                    lp_all = _log_softmax_1d(all_z)
                    lp_fin = lp_all[:m_fin]
                    p_outside_q = float(np.clip(math.exp(float(lp_all[m_fin])), 0.0, 1.0))
                    if bool(sl.is_db_fin.any()) and bool((~sl.is_db_fin).any()):
                        best_db_lp = float(np.max(lp_fin[sl.is_db_fin]))
                        min_db_lp = float(np.min(lp_fin[sl.is_db_fin]))
                        r1_ok = (sl.phys_gap_db_fin >= self.cfg.r1_nd_phys_floor) | (
                            sl.nd_gap_db_fin >= self.cfg.r1_nd_jdiff_floor
                        )
                        blocked = (~sl.is_db_fin) & (~r1_ok)
                        if blocked.any():
                            lp_fin = np.where(blocked, np.minimum(lp_fin, best_db_lp - 2.00), lp_fin)
                        nd_pos = np.flatnonzero(~sl.is_db_fin)
                        if (float(np.max(sl.nd_gap_db_fin[nd_pos])) < 0.0 or float(np.max(sl.phys_gap_db_fin[nd_pos])) < 0.0) and len(nd_pos) > 2:
                            nd_ord = sorted(nd_pos.tolist(), key=lambda i: (-float(lp_fin[i]), sl.keys[i]))
                            for tail_i in nd_ord[2:]:
                                lp_fin[tail_i] = min(lp_fin[tail_i], min_db_lp - 0.50)
                    key_to_lp = dict(zip(sl.keys, lp_fin.tolist(), strict=True))
                    min_fin_lp = float(np.min(lp_fin))
                    min_db_fin_lp = float(np.min(lp_fin[sl.is_db_fin])) if bool(sl.is_db_fin.any()) else min_fin_lp

                    db_tail_base = min_db_fin_lp - 2.0
                    nd_tail_base = min_fin_lp - 2.5
                    for j_i in range(nv):
                        r = int(idx[j_i])
                        mk = feats.metric_keys[r]
                        if mk in key_to_lp:
                            lk[j_i] = key_to_lp[mk]
                        elif bool(is_db_q[j_i]):
                            lk[j_i] = db_tail_base + 0.01 * float(np.clip(u_phys[r], -20.0, 20.0))
                        elif bool(is_nd_sa_q[j_i]):
                            lk[j_i] = nd_tail_base + 0.01 * float(np.clip(u_nd_sa[r], -20.0, 20.0))

                    best_fin_i = min(range(len(sl.keys)), key=lambda i: (-float(lp_fin[i]), sl.keys[i]))
                    if not bool(sl.is_db_fin[best_fin_i]):
                        sa_nd_r1_queries += 1
                    best_sa_lp = float(np.max(lp_fin))
                else:
                    best_sa_lp = -1e6

                if p2_elig.any():
                    s_p2_e = s_p2_q[p2_elig]
                    p2_keys_e = [feats.metric_keys[int(r)] for r in idx[p2_elig]]
                    lp_p2_base = _dedup_log_softmax_1d(s_p2_e, p2_keys_e, base_cfg.p2_temp)
                    if not has_db:
                        if has_nd_sa and sl.keys:
                            pi_p2_empty = 0.25
                            lk[is_nd_sa_q] = lk[is_nd_sa_q] + math.log(1.0 - pi_p2_empty)
                            lk[p2_elig] = math.log(pi_p2_empty) + lp_p2_base
                        else:
                            lk[p2_elig] = lp_p2_base
                    else:
                        max_p2_m = float(np.max(p2_fwd6_margin[p2_elig]))
                        if has_nd_sa:
                            if p_ab_q >= 0.72 and max_p2_m >= 0.60:
                                pi_p2 = float(np.clip(0.15 * p_ab_q * _sigmoid(1.5 * (max_p2_m - 0.60)), 0.002, 0.15))
                                lp_p2 = _cap_below_monotonic(math.log(pi_p2) + lp_p2_base, best_sa_lp - 1e-3)
                            else:
                                min_sa_all = float(np.min(lk[is_db_q | is_nd_sa_q]))
                                lp_p2 = _cap_below_monotonic(lp_p2_base, min_sa_all - 1e-3)
                            lk[p2_elig] = lp_p2
                        else:
                            pi_p2 = float(
                                np.clip(
                                    0.90 * _sigmoid(1.8 * (p_ab_q - 0.28) + 1.8 * (max_p2_m + 0.30)),
                                    base_cfg.p2_min_pi,
                                    base_cfg.p2_max_pi,
                                )
                            )
                            lp_p2 = math.log(pi_p2) + lp_p2_base
                            lk[is_db_q] = lk[is_db_q] + math.log(1.0 - pi_p2)
                            best_db_lp = float(np.max(lk[is_db_q]))
                            allow_p2_r1 = (
                                (not has_c1_hi)
                                and (p_ab_q >= base_cfg.p2_r1_open_thr)
                                and (max_p2_m >= base_cfg.p2_r1_margin_thr)
                            )
                            if not allow_p2_r1:
                                lp_p2 = _cap_below_monotonic(lp_p2, best_db_lp - 1e-3)
                            lk[p2_elig] = lp_p2
                            if float(np.max(lp_p2)) > best_db_lp:
                                p2_r1_queries += 1

            if bool(c1_hi_q.any()) and (not physics_only) and (fge_q > 0.0):
                c1_promoted_queries += 1
                best_j = int(np.argmax(lk))
                if bool(c1_hi_q[best_j]):
                    c1_boosted_r1_queries += 1

            row_scores[idx] = lk

            order = sorted(
                range(nv),
                key=lambda j: (
                    -float(lk[j]),
                    feats.metric_keys[int(idx[j])],
                    -float(u_phys[int(idx[j])]),
                    feats.smiles[int(idx[j])],
                ),
            )
            seen_keys: set[str] = set()
            rank = 0
            for j in order:
                if lk[j] <= -5e5:
                    continue
                r = int(idx[j])
                mk = feats.metric_keys[r]
                if mk and mk in seen_keys:
                    continue
                if mk:
                    seen_keys.add(mk)
                rank += 1
                out_qids.append(qid)
                out_ranks.append(rank)
                out_mkeys.append(mk)
                out_smis.append(feats.smiles[r])
                out_scores.append(float(lk[j]))
                out_is_db.append(bool(is_db_q[j]))
                out_is_p2.append(bool(is_p2_q[j]))
                out_c1_prom.append(bool(c1_hi_q[j]))
                if bool(is_p2_q[j]):
                    p2_entered_top25 += 1
                if rank >= k:
                    break

            qs_rows.append(
                {
                    "qid": qid,
                    "fit_gate": fg_q,
                    "fg_eff": fge_q,
                    "p_absent_db": p_ab_q,
                    "p_outside_finalists": p_outside_q,
                    "n_finalists": len(sl.keys),
                    "has_c1_hi": has_c1_hi,
                    "n_p2_eligible": int(p2_elig.sum()),
                }
            )

        issued_df = pl.DataFrame(
            {
                "qid": pl.Series(out_qids, dtype=pl.Int64),
                "rank": pl.Series(out_ranks, dtype=pl.Int32),
                "metric_key": pl.Series(out_mkeys, dtype=pl.String),
                "smiles": pl.Series(out_smis, dtype=pl.String),
                "score": pl.Series(out_scores, dtype=pl.Float64),
                "is_db": pl.Series(out_is_db, dtype=pl.Boolean),
                "is_pass2": pl.Series(out_is_p2, dtype=pl.Boolean),
                "c1_promoted": pl.Series(out_c1_prom, dtype=pl.Boolean),
            }
        )
        qs_df = pl.DataFrame(qs_rows) if qs_rows else pl.DataFrame(schema={"qid": pl.Int64})
        audit = {
            "n_queries": nq,
            "c1_promoted_queries": c1_promoted_queries,
            "c1_boosted_r1_queries": c1_boosted_r1_queries,
            "p2_eligible_queries": p2_eligible_queries,
            "p2_entered_top25_rows": p2_entered_top25,
            "sa_nondb_r1_queries": sa_nd_r1_queries,
            "p2_r1_queries": p2_r1_queries,
            "mean_fit_gate": round(float(qs_df["fit_gate"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_fg_eff": round(float(qs_df["fg_eff"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_p_absent_db": round(float(qs_df["p_absent_db"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_p_outside_finalists": round(float(qs_df["p_outside_finalists"].mean()), 5) if qs_df.height > 0 else 0.0,
        }
        return issued_df, qs_df, row_scores, audit

    def save(self, out_dir: Path | str) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.base_issuer.save(d / "base_model")
        ek_meta = {
            "schema_version": EXACT_KEY_SCHEMA_VERSION,
            "n_fin_features": len(FIN_FEATURE_NAMES),
            "n_mlp_features": len(MLP_FEATURE_NAMES),
            "n_out_features": len(OUT_FEATURE_NAMES),
            "fin_feature_names": list(FIN_FEATURE_NAMES),
            "mlp_feature_names": list(MLP_FEATURE_NAMES),
            "out_feature_names": list(OUT_FEATURE_NAMES),
            "cfg": self.cfg.to_dict(),
            "folds": [
                {
                    "fold": fm.fold,
                    "exact_key_model": fm.exact_key_model.to_dict(),
                    "fit_gate_v31": fm.fit_gate_v31.to_dict() if fm.fit_gate_v31 is not None else None,
                    "c1_joint_model": fm.c1_joint_model.to_dict() if fm.c1_joint_model is not None else None,
                }
                for fm in self.folds
            ],
        }
        (d / "exact_key_meta.json").write_text(json.dumps(ek_meta, indent=2) + "\n")

    @classmethod
    def load(cls, model_dir: Path | str) -> UnifiedExactKeyIssuer:
        d = Path(model_dir)
        base_issuer = CleanSlimStackIssuer.load(d / "base_model")
        ek_meta = json.loads((d / "exact_key_meta.json").read_text())
        actual_sv = ek_meta.get("schema_version")
        if actual_sv == "v3.2_r3":
            from casmi.specworld.exact_key_issuer_v32 import UnifiedExactKeyIssuer as _UnifiedExactKeyIssuerV32

            return _UnifiedExactKeyIssuerV32.load(d)  # type: ignore[return-value]
        if actual_sv != EXACT_KEY_SCHEMA_VERSION:
            raise ValueError(
                f"[UnifiedExactKeyIssuer.load] Incompatible schema_version in {d}: "
                f"got {actual_sv!r}, expected {EXACT_KEY_SCHEMA_VERSION!r} (or 'v3.2_r3')."
            )
        cfg = ExactKeyIssuerConfig.from_dict(ek_meta["cfg"])
        base_by_fold = {fm.fold: fm for fm in base_issuer.folds}
        folds: list[ExactKeyFoldModel] = []
        for fmeta in ek_meta["folds"]:
            f = int(fmeta["fold"])
            fg_raw = fmeta.get("fit_gate_v31")
            c1_raw = fmeta.get("c1_joint_model")
            ek_mdl = UnifiedExactKeyModel.from_dict(fmeta["exact_key_model"])
            if ek_mdl.fin_feature_names != FIN_FEATURE_NAMES or len(ek_mdl.fin_w) != len(FIN_FEATURE_NAMES):
                raise ValueError(
                    f"[UnifiedExactKeyIssuer.load] Incompatible finalist feature schema in {d} "
                    f"(fold {f}): got {len(ek_mdl.fin_w)} features ({ek_mdl.fin_feature_names[:4]}...), "
                    f"expected {len(FIN_FEATURE_NAMES)} ({FIN_FEATURE_NAMES[:4]}...)."
                )
            if ek_mdl.mlp_feature_names != MLP_FEATURE_NAMES or len(ek_mdl.mlp_mu) != len(MLP_FEATURE_NAMES):
                raise ValueError(
                    f"[UnifiedExactKeyIssuer.load] Incompatible MLP feature schema in {d} "
                    f"(fold {f}): got {len(ek_mdl.mlp_mu)} features, expected {len(MLP_FEATURE_NAMES)}."
                )
            if ek_mdl.out_feature_names != OUT_FEATURE_NAMES or len(ek_mdl.out_w) != len(OUT_FEATURE_NAMES):
                raise ValueError(
                    f"[UnifiedExactKeyIssuer.load] Incompatible OUTSIDE feature schema in {d} "
                    f"(fold {f}): got {len(ek_mdl.out_w)} features, expected {len(OUT_FEATURE_NAMES)}."
                )
            # Fail-closed exact tensor shape, normalization-scale & finiteness validation
            # (rejects malformed matrices, sd <= 0, or non-finite params that would emit NaN logits!)
            d_fin = len(FIN_FEATURE_NAMES)
            d_mlp = len(MLP_FEATURE_NAMES)
            d_out = len(OUT_FEATURE_NAMES)
            h_dim = int(ek_mdl.mlp_w1.shape[1]) if ek_mdl.mlp_w1.ndim == 2 else -1
            if (
                ek_mdl.fin_w.shape != (d_fin,)
                or ek_mdl.mlp_mu.shape != (d_mlp,)
                or ek_mdl.mlp_sd.shape != (d_mlp,)
                or ek_mdl.mlp_w1.shape != (d_mlp, h_dim)
                or h_dim < 0
                or ek_mdl.mlp_b1.shape != (h_dim,)
                or ek_mdl.mlp_w2.shape != (h_dim,)
                or ek_mdl.out_mu.shape != (d_out,)
                or ek_mdl.out_sd.shape != (d_out,)
                or ek_mdl.out_w.shape != (d_out,)
                or not (
                    bool(np.all(np.isfinite(ek_mdl.fin_w)))
                    and bool(np.all(np.isfinite(ek_mdl.mlp_mu)))
                    and bool(np.all(np.isfinite(ek_mdl.mlp_sd)))
                    and bool(np.all(ek_mdl.mlp_sd > 0.0))
                    and bool(np.all(np.isfinite(ek_mdl.mlp_w1)))
                    and bool(np.all(np.isfinite(ek_mdl.mlp_b1)))
                    and bool(np.all(np.isfinite(ek_mdl.mlp_w2)))
                    and bool(np.all(np.isfinite(ek_mdl.out_mu)))
                    and bool(np.all(np.isfinite(ek_mdl.out_sd)))
                    and bool(np.all(ek_mdl.out_sd > 0.0))
                    and bool(np.all(np.isfinite(ek_mdl.out_w)))
                    and math.isfinite(ek_mdl.out_bias)
                    and math.isfinite(ek_mdl.nondb_logit_shift)
                )
            ):
                raise ValueError(
                    f"[UnifiedExactKeyIssuer.load] Invalid tensor shape, non-finite parameters, or non-positive normalization scale "
                    f"in exact_key_model ({d}, fold {f})!"
                )
            fg_mdl: FitGateV2Model | None = None
            if fg_raw is not None:
                if not isinstance(fg_raw, dict):
                    raise ValueError(
                        f"[UnifiedExactKeyIssuer.load] Invalid fit_gate_v31 payload in {d} (fold {f}): expected dict or None."
                    )
                fg_mdl = FitGateV2Model.from_dict(fg_raw)
                n_s = len(fg_mdl.sensor_names)
                fg_scale = np.asarray(fg_mdl.scale, dtype=np.float64)
                fg_q50 = np.asarray(fg_mdl.q50, dtype=np.float64)
                fg_weights = np.asarray(fg_mdl.sensor_weights, dtype=np.float64)
                fg_floors = np.asarray(fg_mdl.sensor_floors, dtype=np.float64)
                if (
                    n_s <= 0
                    or fg_scale.shape != (n_s,)
                    or fg_q50.shape != (n_s,)
                    or fg_weights.shape != (n_s,)
                    or fg_floors.shape != (n_s,)
                    or not (
                        bool(np.all(np.isfinite(fg_scale)))
                        and bool(np.all(fg_scale > 0.0))
                        and bool(np.all(np.isfinite(fg_q50)))
                        and bool(np.all(np.isfinite(fg_weights)))
                        and bool(np.all(np.isfinite(fg_floors)))
                        and math.isfinite(fg_mdl.deadband_lo)
                        and math.isfinite(fg_mdl.deadband_hi)
                    )
                ):
                    raise ValueError(
                        f"[UnifiedExactKeyIssuer.load] Invalid vector shape, non-finite parameters, or non-positive scale "
                        f"in fit_gate_v31 ({d}, fold {f})!"
                    )
            c1_mdl: RegularizedLogisticModel | None = None
            if c1_raw is not None:
                if not isinstance(c1_raw, dict):
                    raise ValueError(
                        f"[UnifiedExactKeyIssuer.load] Invalid c1_joint_model payload in {d} (fold {f}): expected dict or None."
                    )
                c1_mdl = RegularizedLogisticModel.from_dict(c1_raw)
                n_c1 = len(C1_JOINT_FEATURE_NAMES)
                if (
                    c1_mdl.feature_names != C1_JOINT_FEATURE_NAMES
                    or c1_mdl.coef.shape != (n_c1,)
                    or c1_mdl.mu.shape != (n_c1,)
                    or c1_mdl.sd.shape != (n_c1,)
                    or not (
                        bool(np.all(np.isfinite(c1_mdl.coef)))
                        and bool(np.all(np.isfinite(c1_mdl.mu)))
                        and bool(np.all(np.isfinite(c1_mdl.sd)))
                        and bool(np.all(c1_mdl.sd > 0.0))
                        and math.isfinite(c1_mdl.bias)
                    )
                ):
                    raise ValueError(
                        f"[UnifiedExactKeyIssuer.load] Incompatible c1_joint_model schema/params in {d} "
                        f"(fold {f}): got names={c1_mdl.feature_names} coef_shape={c1_mdl.coef.shape}, "
                        f"expected {n_c1} finite features ({C1_JOINT_FEATURE_NAMES[:4]}...)."
                    )
            folds.append(
                ExactKeyFoldModel(
                    fold=f,
                    base_fold=base_by_fold[f],
                    exact_key_model=ek_mdl,
                    fit_gate_v31=fg_mdl,
                    c1_joint_model=c1_mdl,
                )
            )
        return cls(cfg, folds)
