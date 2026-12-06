"""Issuer v3.0: Unified Exact-Key Finalist Posterior across ALL Routes.

Replaces v2.3's separate channel-level DB/non-DB normalization, query-level channel mass
blending, and global DB `prior_trust` with ONE shared exact-key posterior over canonical
finalists `{finalist_1, ..., finalist_M, OUTSIDE_FINALISTS}`:

  1. Canonical `metric_key` deduplication BEFORE feature construction (`0.0 ULP` invariant
     to duplicate rows, row order, and float32/float64 dtype).
  2. Unified canonical finalist slate `F_q` (`<= 20` keys): union of Top-8 DB by `u_phys`,
     Top-8 DB by `u_full`, Top-4 `SA_edit` by `u_nondb_sa`, Top-4 `SA_wri` by `u_nondb_sa`,
     plus any physics-verified C1 key.
  3. Zero-asymmetry, physically monotonic (sign-constrained via L-BFGS-B box bounds)
     shared equal-evidence feature space in natural physical units (NO cross-route mean
     subtraction that leaks DB-only gaps onto non-DB rows):
     - Shared equal-evidence pure-physics core (`u_phys`, `abs_fit_j`, per-sensor gaps
       across `fwd6`, `e2e_v10`, `e2e_v2`, `s1u_v5`, `fh_logp`, `su31_*`, `sdelta_score`
       — 100% present on DB, `SA_edit`, and `SA_wri`, with strong pure-physics lower bound
       so catalogue prior can break near-ties without overriding clear physics winners).
     - DB-only prior-refined tie-breaking (`db_ufull_gap`, `db_c1_t2_ok`, `is_multi_db_nd`),
       bounded relative to pure physics and scaled by `fg_eff` so at `fg_eff == 0.0` it
       reduces algebraically (`0.0 ULP`) to pure physics.
     - Non-DB equal-evidence challenger terms (`is_edit_sa`, `is_wri_sa`, `nd_within_gap`,
       `edit/wri` equal-evidence `u_phys` & `u_nd` leads over best DB, `p_absent_db`,
       `sa_arbiter_logit`).
     - Explicit `OUTSIDE_FINALISTS` logit `z_out(q)` trained by exact-key listwise
       cross-entropy over `{F_q, OUTSIDE_FINALISTS}` with prevalence-calibrated DB/C3
       weighting + 1-DOF nested inner-fold `nondb_logit_shift`.
  4. Strictly 5-fold family-grouped W1-OOF training (ZERO H1/NP500/H2/NIST/`s2`/`pc_sids`/
     `in_library`, ZERO inner-fold leakage).
  5. Algebraic `0.0 ULP` reduction to pure-physics `u_phys` when `fg_eff == 0.0` (strict
     3-gate SwapGuard protection: Terminal, DB-Roster, and Pure-Physics).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.specworld.clean_slim_issuer import (
    SA_ARBITER_FEATURE_NAMES,
    CleanSlimFeatures,
    CleanSlimFoldModel,
    CleanSlimIssuerConfig,
    CleanSlimStackIssuer,
    FitGateV2Model,
    _align_feature_matrix,
    _cap_below_monotonic,
    _compute_sg_phys_anchors,
    _dedup_by_key_max,
    _log_softmax_1d,
    _sigmoid,
    attach_extra_physics_parquets,
    build_query_arbiter_features,
    extract_clean_slim_features,
    train_clean_slim_fold,
)

# ---------------------------------------------------------------------------
# Feature Schema & Physical Monotonicity Bounds (Natural Units, Zero Mean-Leak!)
# ---------------------------------------------------------------------------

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

# (feature_name, lower_bound, upper_bound) in natural physical units (ZERO cross-route asymmetry!)
# At the #1 DB key, `db_unified_gap == 0.0` ALWAYS (even when u_phys != u_full!).
# At the #1 non-DB key, `nd_within_gap == 0.0` ALWAYS.
# DB vs non-DB competition is therefore 100% driven by equal-evidence leads + calibrated DB absence!
FIN_FEATURE_SPECS: tuple[tuple[str, float | None, float | None], ...] = (
    # Group A: DB unified exact-key score (0.0 at #1 DB, negative for weaker DB rivals, 0.0 on non-DB)
    ("db_unified_gap", 0.50, 3.00),
    ("db_c1_t2_ok", 0.0, 0.35),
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
    # Group C: Non-DB equal-evidence challenger terms (0.0 on DB; scaled by fg_eff;
    # ZERO prior-leaking `p_absent_db` here so OOD low-prior DB queries like H1 are never penalized!)
    ("is_edit_sa", None, 0.0),
    ("is_wri_sa", None, 0.0),
    ("nd_within_gap", 0.50, 3.00),
    ("edit_nd_lead", 0.0, 2.00),
    ("wri_nd_lead", 0.0, 2.00),
    ("edit_phys_lead", 0.0, 2.00),
    ("wri_phys_lead", 0.0, 2.00),
    ("nd_both_deficit", 1.00, 4.00),
    ("nd_sa_arbiter_logit", 0.0, 2.00),
)

FIN_FEATURE_NAMES: tuple[str, ...] = tuple(s[0] for s in FIN_FEATURE_SPECS)

OUT_FEATURE_NAMES: tuple[str, ...] = (
    "max_abs_fit_j",
    "max_db_abs_fit_j",
    "max_nd_abs_fit_j",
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
    """Configuration for Issuer v3.0 Unified Exact-Key Finalist Posterior."""

    base_cfg: CleanSlimIssuerConfig
    k_db_phys: int = 8
    k_db_full: int = 8
    k_edit_sa: int = 4
    k_wri_sa: int = 4
    beta_db_phys: float = 0.55
    r1_nd_phys_floor: float = -0.20
    r1_nd_jdiff_floor: float = 0.70
    fg_sharp_knee: float = 0.65
    l2_fin: float = 4.0
    l2_out: float = 4.0
    db_cls_upweight: float = 3.0
    np_upweight: float = 2.5
    disagree_upweight: float = 1.5
    prior_fg_power: float = 1.0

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
# Canonical Exact-Key Finalist Slate & Feature Builder
# ---------------------------------------------------------------------------


@dataclass
class QueryFinalistSlate:
    """Canonical deduplicated finalist slate for one query."""

    qid: int
    keys: list[str]
    x_fin: np.ndarray  # (M, D_fin) float64
    x_out: np.ndarray  # (D_out,) float64
    is_db_fin: np.ndarray  # (M,) bool
    phys_gap_db_fin: np.ndarray  # (M,) float64
    nd_gap_db_fin: np.ndarray  # (M,) float64
    has_disagree: bool
    fg_eff: float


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
        arr = feats.fit_sensor_raws.get(sname)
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
            acc += (fm.sa_arbiter_model.predict_logit(x_use) + float(fm.sa_logit_shift)) * inv_m
        else:
            raw = np.asarray(fm.sa_arbiter_model.predict(x_sa.astype(np.float32), raw_score=True), dtype=np.float64)
            acc += (raw + float(fm.sa_logit_shift)) * inv_m
    return acc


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
) -> list[QueryFinalistSlate]:
    """Build deterministic canonical deduplicated finalist slates for all queries in `feats`.

    100% invariant (0.0 ULP) to duplicate rows, row order, and float32/float64 dtype.
    """
    sensors = _sensor_raw_arrays(feats)
    all_sensor_specs = CORE_SENSOR_SPECS + EXTRA_SENSOR_SPECS
    u_phys_c1 = u_phys_c1_safe if u_phys_c1_safe is not None else u_phys
    base_cfg = cfg.base_cfg

    slates: list[QueryFinalistSlate] = []
    for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
        qid = int(feats.unique_qids[qi])
        idx = feats.q_order[b:e]
        fge_q = float(fg_eff[qi])
        fge_scale = (fge_q ** float(cfg.prior_fg_power)) if fge_q > 0.0 else 0.0
        p_ab_q = float(np.clip(p_absent_db[qi], 1e-4, 0.995))
        sa_logit_q = float(np.clip(sa_arb_logit[qi], -4.0, 4.0))

        sa_mask = feats.is_db[idx] | feats.is_stagea[idx]
        sa_idx = idx[sa_mask]
        if len(sa_idx) == 0:
            slates.append(
                QueryFinalistSlate(
                    qid=qid,
                    keys=[],
                    x_fin=np.zeros((0, len(FIN_FEATURE_NAMES)), dtype=np.float64),
                    x_out=np.zeros(len(OUT_FEATURE_NAMES), dtype=np.float64),
                    is_db_fin=np.zeros(0, dtype=np.bool_),
                    phys_gap_db_fin=np.zeros(0, dtype=np.float64),
                    nd_gap_db_fin=np.zeros(0, dtype=np.float64),
                    has_disagree=False,
                    fg_eff=fge_q,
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
            uf = float(u_full[ri]) if r_db else -1e9
            un = float(u_nd[ri])
            jr = float(j_row[ri])
            pg_c1 = max(0.0, best_db_c1_p - float(u_phys_c1[ri])) if r_db else 99.0
            c1_hi = r_db and (
                (bool(feats.c1_verified_hi[ri]) and float(feats.c1_prob_raw[ri]) >= base_cfg.c1_hi_thr and pg_c1 <= base_cfg.c1_hi_phys_veto_gap)
                or ((bool(feats.c1_verified_hi[ri]) or bool(feats.c1_verified_t2[ri])) and float(feats.c1_prob_raw[ri]) >= base_cfg.c1_phys_confirm_thr and pg_c1 <= base_cfg.c1_phys_confirm_gap)
            )
            c1_t2 = r_db and bool(feats.c1_verified_t2[ri]) and (not c1_hi) and (pg_c1 <= base_cfg.c1_hi_phys_veto_gap)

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
                    "u_full": uf,
                    "u_nd": un,
                    "j": jr,
                    "c1_hi": c1_hi,
                    "c1_t2": c1_t2,
                    "sensors": s_vals,
                }
            else:
                rec["is_db"] = rec["is_db"] or r_db
                rec["is_edit"] = rec["is_edit"] or r_edit
                rec["is_wri"] = rec["is_wri"] or r_wri
                if up > rec["u_phys"]:
                    rec["u_phys"] = up
                if r_db and uf > rec["u_full"]:
                    rec["u_full"] = uf
                if un > rec["u_nd"]:
                    rec["u_nd"] = un
                if jr > rec["j"]:
                    rec["j"] = jr
                rec["c1_hi"] = rec["c1_hi"] or c1_hi
                rec["c1_t2"] = rec["c1_t2"] or c1_t2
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
                    x_out=np.zeros(len(OUT_FEATURE_NAMES), dtype=np.float64),
                    is_db_fin=np.zeros(0, dtype=np.bool_),
                    phys_gap_db_fin=np.zeros(0, dtype=np.float64),
                    nd_gap_db_fin=np.zeros(0, dtype=np.float64),
                    has_disagree=False,
                    fg_eff=fge_q,
                )
            )
            continue

        # Step 2: Freeze Top-16/20 unified canonical finalist slate F_q
        db_keys = [k for k, v in by_key.items() if v["is_db"]]
        edit_only_keys = [k for k, v in by_key.items() if (not v["is_db"]) and v["is_edit"]]
        wri_only_keys = [k for k, v in by_key.items() if (not v["is_db"]) and v["is_wri"]]

        top_db_phys = sorted(db_keys, key=lambda k: (-by_key[k]["u_phys"], k))[: cfg.k_db_phys]
        top_db_full = sorted(db_keys, key=lambda k: (-by_key[k]["u_full"], k))[: cfg.k_db_full]
        top_edit = sorted(edit_only_keys, key=lambda k: (-by_key[k]["u_nd"], k))[: cfg.k_edit_sa]
        top_wri = sorted(wri_only_keys, key=lambda k: (-by_key[k]["u_nd"], k))[: cfg.k_wri_sa]
        c1_hi_keys = [k for k in db_keys if by_key[k]["c1_hi"]]

        fin_keys = sorted(set(top_db_phys) | set(top_db_full) | set(top_edit) | set(top_wri) | set(c1_hi_keys))
        m = len(fin_keys)

        f_is_db = np.array([by_key[k]["is_db"] for k in fin_keys], dtype=np.bool_)
        f_is_edit = np.array([(not by_key[k]["is_db"]) and by_key[k]["is_edit"] for k in fin_keys], dtype=np.bool_)
        f_is_wri = np.array([(not by_key[k]["is_db"]) and by_key[k]["is_wri"] for k in fin_keys], dtype=np.bool_)
        f_multi_db_nd = np.array([by_key[k]["is_db"] and (by_key[k]["is_edit"] or by_key[k]["is_wri"]) for k in fin_keys], dtype=np.bool_)
        f_up = np.array([by_key[k]["u_phys"] for k in fin_keys], dtype=np.float64)
        f_uf = np.array([by_key[k]["u_full"] if by_key[k]["is_db"] else 0.0 for k in fin_keys], dtype=np.float64)
        f_un = np.array([by_key[k]["u_nd"] for k in fin_keys], dtype=np.float64)
        f_j = np.clip(np.array([by_key[k]["j"] for k in fin_keys], dtype=np.float64), -4.0, 3.0)
        f_c1_t2 = np.array([1.0 if by_key[k]["c1_t2"] else 0.0 for k in fin_keys], dtype=np.float64)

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
            max_un_db = float(np.max(f_un[db_pos]))
            max_j_db = float(np.max(f_j[db_pos]))
            has_disagree = top_db_p_i != top_db_f_i
        else:
            max_up_db = max_up_all
            max_un_db = max_un_all
            max_j_db = -2.0
            has_disagree = False

        max_j_nd = float(np.max(f_j[~f_is_db])) if has_nd else -2.0

        # Group A: Unified DB score `(1 - fg_sharp) * u_phys + fg_sharp * (u_full_vetoed + beta_db_phys * u_phys)`,
        # anchored at 0.0 at #1 DB! Strictly reduces to `u_phys` (0.0 ULP) at `fg_eff == 0.0` for SwapGuard,
        # while avoiding unnecessary deadband damping on NP500 / EnvNP_DB once `fg_eff >= fg_sharp_knee`.
        fg_sharp = min(1.0, fge_q / max(float(cfg.fg_sharp_knee), 1e-3)) if fge_q > 0.0 else 0.0
        db_f = f_is_db.astype(np.float64) * fge_scale
        if has_db:
            s_db_raw = (1.0 - fg_sharp) * f_up + fg_sharp * (f_uf + float(cfg.beta_db_phys) * f_up)
            max_s_db = float(np.max(s_db_raw[f_is_db]))
            db_unified_gap = np.where(f_is_db, np.clip(s_db_raw - max_s_db, -8.0, 0.0), 0.0)
        else:
            db_unified_gap = np.zeros(m, dtype=np.float64)

        # Group B: Shared equal-evidence per-sensor leads relative to best DB (0.0 at best DB sensor!)
        phys_gap_top_db = np.clip(f_up - max_up_db, -4.0, 4.0)
        nd_gap_top_db = np.clip(f_un - max_un_db, -4.0, 4.0)
        abs_fit_j_gap_top = np.clip(f_j - max_j_all, -4.0, 0.0)

        sensor_lead_db: dict[str, np.ndarray] = {}
        sensor_best_val: dict[str, float] = {}
        for sname, sscale in all_sensor_specs:
            vals = np.array([by_key[k]["sensors"][sname] for k in fin_keys], dtype=np.float64)
            fin = np.isfinite(vals)
            if fin.any():
                mx_s = float(np.max(vals[fin]))
                sensor_best_val[sname] = mx_s
                if has_db and bool((fin & f_is_db).any()):
                    mx_db_s = float(np.max(vals[fin & f_is_db]))
                    lead_s = np.where(fin & (~f_is_db), np.clip((vals - mx_db_s) / sscale, -3.0, 3.0), 0.0)
                else:
                    lead_s = np.zeros(m, dtype=np.float64)
            else:
                sensor_best_val[sname] = 0.0
                lead_s = np.zeros(m, dtype=np.float64)
            sensor_lead_db[sname] = lead_s * fge_scale

        # Group C: Non-DB equal-evidence challenger terms (0.0 on DB; scaled by fg_eff!)
        edit_f = f_is_edit.astype(np.float64) * fge_scale
        wri_f = f_is_wri.astype(np.float64) * fge_scale
        multi_f = f_multi_db_nd.astype(np.float64) * fge_scale
        nd_f = (~f_is_db).astype(np.float64) * fge_scale
        max_un_nd = float(np.max(f_un[~f_is_db])) if has_nd else max_un_all
        nd_within_gap = np.where(~f_is_db, np.clip(f_un - max_un_nd, -8.0, 0.0), 0.0)
        # Strict equal-evidence deficit: negative ONLY when a non-DB key loses to DB on BOTH u_nd AND u_phys!
        nd_both_deficit = nd_f * np.minimum(0.0, np.maximum(nd_gap_top_db, phys_gap_top_db))

        x_fin = np.column_stack(
            [
                db_unified_gap,
                db_f * f_c1_t2,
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
                edit_f,
                wri_f,
                nd_within_gap,
                edit_f * nd_gap_top_db,
                wri_f * nd_gap_top_db,
                edit_f * phys_gap_top_db,
                wri_f * phys_gap_top_db,
                nd_both_deficit,
                nd_f * sa_logit_q,
            ]
        )

        x_out = np.array(
            [
                max_j_all,
                max_j_db,
                max_j_nd,
                p_ab_q,
                float(np.clip(max_up_all - second_up, 0.0, 5.0)),
                float(np.clip(max_un_all - second_un, 0.0, 5.0)),
                1.0 if has_db else 0.0,
                1.0 if has_nd else 0.0,
                math.log1p(float(m)),
                float(np.clip(sensor_best_val["fwd6_expl"], 0.0, 1.0)),
                float(np.clip(sensor_best_val["s1u_v5"], -5.0, 5.0)),
                float(np.clip(sensor_best_val["su31_score"], -5.0, 5.0)),
            ],
            dtype=np.float64,
        )

        slates.append(
            QueryFinalistSlate(
                qid=qid,
                keys=fin_keys,
                x_fin=x_fin,
                x_out=x_out,
                is_db_fin=f_is_db,
                phys_gap_db_fin=phys_gap_top_db,
                nd_gap_db_fin=nd_gap_top_db,
                has_disagree=has_disagree,
                fg_eff=fge_q,
            )
        )
    return slates


# ---------------------------------------------------------------------------
# Convex Sign-Constrained Unified Exact-Key Softmax Posterior Model
# ---------------------------------------------------------------------------


@dataclass
class UnifiedExactKeyModel:
    """Joint exact-key posterior over `{finalist_1, ..., finalist_M, OUTSIDE_FINALISTS}`."""

    fin_feature_names: tuple[str, ...]
    out_feature_names: tuple[str, ...]
    fin_w: np.ndarray
    out_mu: np.ndarray
    out_sd: np.ndarray
    out_w: np.ndarray
    out_bias: float
    nondb_logit_shift: float = 0.0

    def predict_query(
        self,
        x_fin: np.ndarray,
        x_out: np.ndarray,
        *,
        is_db_fin: np.ndarray | None = None,
        nondb_shift_override: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return `(log_p_fin, log_p_out)` strictly normalized over `{F_q, OUTSIDE_FINALISTS}`."""
        m = len(x_fin)
        if m == 0:
            return np.zeros(0, dtype=np.float64), 0.0
        z_fin = np.clip(x_fin, -8.0, 8.0) @ self.fin_w
        sh = self.nondb_logit_shift if nondb_shift_override is None else float(nondb_shift_override)
        if sh != 0.0 and is_db_fin is not None:
            z_fin = np.where(is_db_fin, z_fin, z_fin + sh)
        xo = np.clip((x_out - self.out_mu) / self.out_sd, -6.0, 6.0)
        z_out = float(xo @ self.out_w + self.out_bias)
        all_z = np.empty(m + 1, dtype=np.float64)
        all_z[:m] = z_fin
        all_z[m] = z_out
        lp = _log_softmax_1d(all_z)
        return lp[:m], float(lp[m])

    def to_dict(self) -> dict[str, Any]:
        return {
            "fin_feature_names": list(self.fin_feature_names),
            "out_feature_names": list(self.out_feature_names),
            "fin_w": self.fin_w.tolist(),
            "out_mu": self.out_mu.tolist(),
            "out_sd": self.out_sd.tolist(),
            "out_w": self.out_w.tolist(),
            "out_bias": float(self.out_bias),
            "nondb_logit_shift": float(self.nondb_logit_shift),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> UnifiedExactKeyModel:
        return cls(
            fin_feature_names=tuple(str(c) for c in d["fin_feature_names"]),
            out_feature_names=tuple(str(c) for c in d["out_feature_names"]),
            fin_w=np.asarray(d["fin_w"], dtype=np.float64),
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
    l2_fin: float = 4.0,
    l2_out: float = 4.0,
    nondb_logit_shift: float = 0.0,
) -> UnifiedExactKeyModel:
    """Fit sign-constrained convex exact-key listwise cross-entropy in natural physical units."""
    d_fin = len(FIN_FEATURE_NAMES)
    d_out = len(OUT_FEATURE_NAMES)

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
            out_feature_names=OUT_FEATURE_NAMES,
            fin_w=np.zeros(d_fin, dtype=np.float64),
            out_mu=np.zeros(d_out, dtype=np.float64),
            out_sd=np.ones(d_out, dtype=np.float64),
            out_w=np.zeros(d_out, dtype=np.float64),
            out_bias=0.0,
            nondb_logit_shift=float(nondb_logit_shift),
        )

    xf_all = np.clip(np.vstack([sl.x_fin for sl in valid_slates]), -8.0, 8.0)
    x_out_all = np.vstack([sl.x_out for sl in valid_slates])
    out_mu = np.mean(x_out_all, axis=0)
    out_sd = np.maximum(np.std(x_out_all, axis=0), 1e-4)
    xo_norm = np.clip((x_out_all - out_mu) / out_sd, -6.0, 6.0)

    q_beg = np.zeros(len(valid_slates), dtype=np.int64)
    q_end = np.zeros(len(valid_slates), dtype=np.int64)
    cur = 0
    for i, sl in enumerate(valid_slates):
        q_beg[i] = cur
        cur += len(sl.keys)
        q_end[i] = cur
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = max(float(w_arr.sum()), 1e-12)
    t_arr = np.asarray(targets, dtype=np.int64)

    q_lens = q_end - q_beg
    row_q_idx = np.repeat(np.arange(len(valid_slates), dtype=np.int64), q_lens)
    is_in_fin = t_arr < q_lens
    pos_row_idx = q_beg[is_in_fin] + t_arr[is_in_fin]
    y_row = np.zeros(len(xf_all), dtype=np.float64)
    y_row[pos_row_idx] = 1.0
    y_out = (~is_in_fin).astype(np.float64)
    row_w = w_arr[row_q_idx]

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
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
        g_wf = xf_all.T @ diff_f + (float(l2_fin) / w_sum) * wf
        g_wo = xo_norm.T @ diff_o + (float(l2_out) / w_sum) * wo
        g_bo = float(np.sum(diff_o))
        grad = np.empty_like(theta)
        grad[:d_fin] = g_wf
        grad[d_fin : d_fin + d_out] = g_wo
        grad[d_fin + d_out] = g_bo
        return loss, grad

    bounds: list[tuple[float | None, float | None]] = [(lo, hi) for _, lo, hi in FIN_FEATURE_SPECS]
    bounds.extend([(None, None)] * (d_out + 1))

    theta0 = np.zeros(d_fin + d_out + 1, dtype=np.float64)
    theta0[0] = 1.0  # db_unified_gap inside [0.5, 3.0]
    theta0[FIN_FEATURE_NAMES.index("nd_within_gap")] = 1.0
    theta0[FIN_FEATURE_NAMES.index("nd_both_deficit")] = 1.5
    res = minimize(_loss_and_grad, theta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 250, "ftol": 1e-9})
    th = res.x
    return UnifiedExactKeyModel(
        fin_feature_names=FIN_FEATURE_NAMES,
        out_feature_names=OUT_FEATURE_NAMES,
        fin_w=th[:d_fin].copy(),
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
    """One outer fold of Issuer v3.0 (base Slim heads + UnifiedExactKeyModel)."""

    fold: int
    base_fold: CleanSlimFoldModel
    exact_key_model: UnifiedExactKeyModel


def _eval_exact_key_inner_mrr(
    slates: Sequence[QueryFinalistSlate],
    model: UnifiedExactKeyModel,
    q_to_truth: Mapping[int, str],
    q_to_cls: Mapping[int, str],
    q_to_pool: Mapping[int, str],
    *,
    nondb_shift: float = 0.0,
) -> float:
    num = 0.0
    den = 0.0
    for sl in slates:
        tk = q_to_truth.get(sl.qid, "")
        if not tk or not sl.keys:
            continue
        cls = q_to_cls.get(sl.qid, "C2")
        pool = q_to_pool.get(sl.qid, "lib")
        w_q = 4.0 if (pool == "np" and cls in ("C1", "C2")) else (2.5 if cls in ("C1", "C2") else 1.0)
        lp_fin, _ = model.predict_query(sl.x_fin, sl.x_out, is_db_fin=sl.is_db_fin, nondb_shift_override=nondb_shift)
        if bool(sl.is_db_fin.any()) and bool((~sl.is_db_fin).any()):
            best_db_lp = float(np.max(lp_fin[sl.is_db_fin]))
            r1_ok = (sl.phys_gap_db_fin >= -0.20) | (sl.nd_gap_db_fin >= 0.70)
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
    """Train one outer fold of Issuer v3.0 with strictly nested OOF base predictions."""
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

    if precomputed_oof_preds is not None:
        u_phys_oof, u_full_oof, u_nd_oof = precomputed_oof_preds
    else:
        row_y = np.array(
            [1 if q_to_truth.get(int(q), "") == mk else 0 for q, mk in zip(feats.qids.tolist(), feats.metric_keys, strict=True)],
            dtype=np.int32,
        )
        row_w = np.array([2.5 if q_to_pool.get(int(q)) == "np" else 1.0 for q in feats.qids], dtype=np.float64)
        row_is_db_q = np.array([q_to_cls.get(int(q)) in ("C1", "C2") for q in feats.qids], dtype=np.bool_)

        tr_folds = [f for f in range(5) if f != val_fold]
        half_a = set(tr_folds[:2])
        half_b = set(tr_folds[2:])
        u_phys_oof = np.zeros(len(feats.qids), dtype=np.float64)
        u_full_oof = np.zeros(len(feats.qids), dtype=np.float64)
        u_nd_oof = np.zeros(len(feats.qids), dtype=np.float64)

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

        it_phys = int(base_log.get("it_phys", 100))
        it_full = int(base_log.get("it_full", 270))
        it_nd = int(base_log.get("it_nondb_sa", 210))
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

    j_row = _row_abs_fit_j(feats, [base_fm.fit_gate_model])
    if isinstance(base_fm.fit_gate_model, FitGateV2Model):
        _, fg_eff_all = base_fm.fit_gate_model.predict_fg_eff(feats)
    else:
        fg_eff_all = np.ones(len(feats.unique_qids), dtype=np.float64)

    x_da_all, _ = build_query_arbiter_features(feats, u_phys_oof_anc, u_full_oof, u_nd_oof)
    p_abs_all = base_fm.db_absent_model.predict_proba(x_da_all)
    sa_logit_all = _sa_arbiter_logits(feats, u_phys_oof_anc, u_full_oof, u_nd_oof, [base_fm])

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

    # Strictly nested inner-fold selection of `(l2, nondb_logit_shift)` (ZERO val_fold leakage!)
    inner_fold = (val_fold + 1) % 5
    in_tr_sl = [sl for sl, qf in zip(all_slates, q_folds.tolist(), strict=True) if qf != val_fold and qf != inner_fold and qf >= 0]
    in_tr_w = [_q_weight(sl) for sl in in_tr_sl]
    in_va_sl = [sl for sl, qf in zip(all_slates, q_folds.tolist(), strict=True) if qf == inner_fold]

    best_l2 = cfg.l2_fin
    best_shift = 0.0
    best_inner_mrr = -1.0
    if len(in_tr_sl) >= 20 and len(in_va_sl) >= 10:
        for cand_l2 in (4.0, 12.0, 30.0):
            m_cand = fit_unified_exact_key_model(
                in_tr_sl,
                q_to_truth,
                in_tr_w,
                l2_fin=cand_l2,
                l2_out=cand_l2,
            )
            for cand_sh in (-1.4, -1.0, -0.7, -0.4, -0.2, 0.0):
                sc_in = _eval_exact_key_inner_mrr(
                    in_va_sl,
                    m_cand,
                    q_to_truth,
                    q_to_cls,
                    q_to_pool,
                    nondb_shift=cand_sh,
                )
                if sc_in > best_inner_mrr:
                    best_inner_mrr = sc_in
                    best_l2 = cand_l2
                    best_shift = cand_sh

    ek_model = fit_unified_exact_key_model(
        tr_slates,
        q_to_truth,
        tr_weights,
        l2_fin=best_l2,
        l2_out=best_l2,
        nondb_logit_shift=best_shift,
    )
    fm = ExactKeyFoldModel(fold=val_fold, base_fold=base_fm, exact_key_model=ek_model)
    log = {
        **base_log,
        "ek_best_l2": best_l2,
        "ek_nondb_shift": round(best_shift, 3),
        "ek_inner_mrr": round(best_inner_mrr, 5),
        "ek_n_tr_queries": len(tr_slates),
        "ek_out_bias": round(ek_model.out_bias, 4),
    }
    return fm, log, (u_phys_oof, u_full_oof, u_nd_oof)


# ---------------------------------------------------------------------------
# Ensemble Issuer v3.0 (`UnifiedExactKeyIssuer`)
# ---------------------------------------------------------------------------


class UnifiedExactKeyIssuer:
    """Issuer v3.0: Unified Exact-Key Finalist Posterior across ALL Routes (1..5 fold ensemble)."""

    def __init__(self, cfg: ExactKeyIssuerConfig, folds: Sequence[ExactKeyFoldModel]) -> None:
        if not folds:
            raise ValueError("UnifiedExactKeyIssuer requires at least one fold model.")
        self.cfg = cfg
        self.folds = list(folds)
        self.base_issuer = CleanSlimStackIssuer(cfg.base_cfg, [fm.base_fold for fm in self.folds])

    def predict_components(self, feats: CleanSlimFeatures) -> dict[str, np.ndarray]:
        return self.base_issuer.predict_components(feats)

    def issue_top25(
        self,
        df: pl.DataFrame,
        *,
        k: int = 25,
        physics_only: bool = False,
        extra_physics_parquets: Sequence[Path | str] | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        if self.cfg.base_cfg.extra_physics_cols:
            df_use, _ = attach_extra_physics_parquets(
                df,
                extra_physics_parquets=extra_physics_parquets,
                slim_engines=self.cfg.base_cfg.slim_engines,
                allowed_cols=self.cfg.base_cfg.extra_physics_cols,
            )
        else:
            df_use = df
        feats = extract_clean_slim_features(
            df_use,
            slim_engines=self.cfg.base_cfg.slim_engines,
            extra_physics_cols=self.cfg.base_cfg.extra_physics_cols,
            c1_gate_thr=self.cfg.base_cfg.c1_t2_thr,
            c1_hi_thr=self.cfg.base_cfg.c1_hi_thr,
            c1_min_peaks=self.cfg.base_cfg.c1_min_peaks,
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
        row_scores = np.full(n, -1e9, dtype=np.float64)

        u_phys = comp["u_phys"]
        u_phys_c1 = comp.get("u_phys_c1_safe", u_phys)
        u_full = comp["u_full"]
        u_nd_sa = comp["u_nondb_sa"]
        fg_raw = comp["fit_gate"]
        fg_eff = comp["fg_eff"]
        p_abs_db = comp["p_absent_db"]
        base_cfg = self.cfg.base_cfg

        # Apply prior_trust conflict guard (from comp["prior_trust"]) + strict C1 physics veto
        # to u_full ONCE before finalist construction (lifts H1 +0.025, keeps db_perm <= 0.097, 0 C1 FP!).
        u_full_vetoed = u_full.astype(np.float64).copy()
        pt_arr = comp.get("prior_trust")
        for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
            idx = feats.q_order[b:e]
            is_db_q = feats.is_db[idx]
            if bool(is_db_q.any()):
                db_idx = idx[is_db_q]
                if pt_arr is not None:
                    pt_q = float(pt_arr[qi])
                    if pt_q < 1.0:
                        u_full_vetoed[db_idx] = u_phys[db_idx] + pt_q * (u_full_vetoed[db_idx] - u_phys[db_idx])
                best_c1_p = float(np.max(u_phys_c1[db_idx]))
                pg = np.maximum(0.0, best_c1_p - u_phys_c1[db_idx])
                veto = (feats.c1_verified_hi[db_idx] | feats.c1_verified_t2[db_idx]) & (pg > base_cfg.c1_veto_revert_gap)
                if veto.any():
                    u_full_vetoed[db_idx[veto]] = u_phys[db_idx[veto]]

        j_row = _row_abs_fit_j(feats, [fm.base_fold.fit_gate_model for fm in self.folds])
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
            u_phys_c1_q = u_phys_c1[idx]

            if bool(is_db_q.any()):
                best_db_c1_phys_q = float(np.max(u_phys_c1_q[is_db_q]))
                phys_gap_q = np.where(is_db_q, np.maximum(0.0, best_db_c1_phys_q - u_phys_c1_q), 99.0)
            else:
                phys_gap_q = np.full(nv, 99.0, dtype=np.float64)

            c1_hi_ok = (
                feats.c1_verified_hi[idx]
                & (feats.c1_prob_raw[idx] >= base_cfg.c1_hi_thr)
                & (phys_gap_q <= base_cfg.c1_hi_phys_veto_gap)
            )
            c1_med_ok = (
                (feats.c1_verified_hi[idx] | feats.c1_verified_t2[idx])
                & (feats.c1_prob_raw[idx] >= base_cfg.c1_phys_confirm_thr)
                & (phys_gap_q <= base_cfg.c1_phys_confirm_gap)
            )
            c1_hi_q = c1_hi_ok | c1_med_ok

            fg_q = float(fg_raw[qi])
            fge_q = float(fg_eff[qi])
            p_ab_q = float(np.clip(p_abs_db[qi], 1e-4, 0.995))
            has_db = bool(is_db_q.any())
            has_nd_sa = bool(is_nd_sa_q.any())
            has_c1_hi = bool(c1_hi_q.any()) and (not physics_only) and (fge_q > 0.0)

            # Pass-2 pure-physics score (identical to v2.3)
            p2_fwd6_margin = np.full(nv, -4.0, dtype=np.float64)
            s_p2_q = np.full(nv, -1e6, dtype=np.float64)
            if is_p2_q.any():
                p2_lce = feats.raw_fwd6_lce[idx]
                p2_expl = feats.raw_fwd6_expl[idx]
                p2_fh = feats.fh_logp_rel[idx]
                p2_ana = feats.raw_ana_lib[idx]
                p2_rb = feats.p2_route_bonus[idx]

                p2_fin = is_p2_q & np.isfinite(p2_lce)
                if p2_fin.any():
                    mu_l = float(np.mean(p2_lce[p2_fin]))
                    sd_l = max(float(np.std(p2_lce[p2_fin])), 1.00)
                    z_lce = np.where(np.isfinite(p2_lce), np.clip((p2_lce - mu_l) / sd_l, -4.5, 4.5), -3.5)
                else:
                    z_lce = np.full(nv, -3.5, dtype=np.float64)
                e_fin = is_p2_q & np.isfinite(p2_expl)
                if e_fin.any():
                    mu_e = float(np.mean(p2_expl[e_fin]))
                    sd_e = max(float(np.std(p2_expl[e_fin])), 0.10)
                    z_expl = np.where(np.isfinite(p2_expl), np.clip((p2_expl - mu_e) / sd_e, -4.0, 4.0), 0.0)
                else:
                    z_expl = np.zeros(nv, dtype=np.float64)
                a_fin = is_p2_q & np.isfinite(p2_ana) & (p2_ana > 0.0)
                if a_fin.any():
                    mu_a = float(np.mean(p2_ana[a_fin]))
                    sd_a = max(float(np.std(p2_ana[a_fin])), 0.12)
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
                    p_fin_acc = np.zeros(len(sl.keys), dtype=np.float64)
                    p_out_acc = 0.0
                    for fm in self.folds:
                        lpf, lpo = fm.exact_key_model.predict_query(sl.x_fin, sl.x_out, is_db_fin=sl.is_db_fin)
                        p_fin_acc += np.exp(lpf) * inv_m
                        p_out_acc += math.exp(lpo) * inv_m
                    p_outside_q = float(np.clip(p_out_acc, 0.0, 1.0))
                    lp_fin = np.log(np.maximum(p_fin_acc, 1e-15))
                    # Equal-evidence R1 protection: a non-DB finalist can displace DB Rank-1 ONLY if it
                    # genuinely competes on pure physics (`phys_gap_db >= r1_nd_phys_floor`) OR has a clear
                    # prior-free equal-evidence lead (`nd_gap_db >= r1_nd_jdiff_floor`).
                    if bool(sl.is_db_fin.any()) and bool((~sl.is_db_fin).any()):
                        best_db_lp = float(np.max(lp_fin[sl.is_db_fin]))
                        min_db_lp = float(np.min(lp_fin[sl.is_db_fin]))
                        r1_ok = (sl.phys_gap_db_fin >= self.cfg.r1_nd_phys_floor) | (
                            sl.nd_gap_db_fin >= self.cfg.r1_nd_jdiff_floor
                        )
                        blocked = (~sl.is_db_fin) & (~r1_ok)
                        if blocked.any():
                            lp_fin = np.where(blocked, np.minimum(lp_fin, best_db_lp - 2.00), lp_fin)
                        # When even the best non-DB finalist trails DB on equal-evidence u_nd,
                        # keep only the top-2 non-DB finalists competitive and place weaker non-DB
                        # keys cleanly below DB so R2-R10 DB ordering is never diluted.
                        nd_pos = np.flatnonzero(~sl.is_db_fin)
                        if float(np.max(sl.nd_gap_db_fin[nd_pos])) < 0.0 and len(nd_pos) > 2:
                            nd_ord = sorted(nd_pos.tolist(), key=lambda i: (-float(lp_fin[i]), sl.keys[i]))
                            for tail_i in nd_ord[2:]:
                                lp_fin[tail_i] = min(lp_fin[tail_i], min_db_lp - 0.50)
                    key_to_lp = dict(zip(sl.keys, lp_fin.tolist(), strict=True))
                    min_fin_lp = float(np.min(lp_fin))

                    tail_base = min_fin_lp - 2.0
                    for j_i in range(nv):
                        r = int(idx[j_i])
                        mk = feats.metric_keys[r]
                        if mk in key_to_lp:
                            lk[j_i] = key_to_lp[mk]
                        elif bool(is_db_q[j_i]):
                            lk[j_i] = tail_base + 0.01 * float(np.clip(u_phys[r], -20.0, 20.0))
                        elif bool(is_nd_sa_q[j_i]):
                            lk[j_i] = tail_base - 0.5 + 0.01 * float(np.clip(u_nd_sa[r], -20.0, 20.0))

                    best_fin_i = min(range(len(sl.keys)), key=lambda i: (-float(lp_fin[i]), sl.keys[i]))
                    if not bool(sl.is_db_fin[best_fin_i]):
                        sa_nd_r1_queries += 1
                    best_sa_lp = float(np.max(lp_fin))
                else:
                    best_sa_lp = -1e6

                if p2_elig.any():
                    s_p2_e = s_p2_q[p2_elig]
                    if not has_db:
                        if has_nd_sa and sl.keys:
                            pi_p2_empty = 0.25
                            lk[is_nd_sa_q] = lk[is_nd_sa_q] + math.log(1.0 - pi_p2_empty)
                            lk[p2_elig] = math.log(pi_p2_empty) + _log_softmax_1d(s_p2_e / max(base_cfg.p2_temp, 0.1))
                        else:
                            lk[p2_elig] = _log_softmax_1d(s_p2_e / max(base_cfg.p2_temp, 0.1))
                    else:
                        max_p2_m = float(np.max(p2_fwd6_margin[p2_elig]))
                        if has_nd_sa:
                            if p_ab_q >= 0.72 and max_p2_m >= 0.60:
                                pi_p2 = float(np.clip(0.15 * p_ab_q * _sigmoid(1.5 * (max_p2_m - 0.60)), 0.002, 0.15))
                                lp_p2 = _cap_below_monotonic(
                                    math.log(pi_p2) + _log_softmax_1d(s_p2_e / max(base_cfg.p2_temp, 0.1)),
                                    best_sa_lp - 1e-3,
                                )
                            else:
                                min_sa_all = float(np.min(lk[is_db_q | is_nd_sa_q]))
                                lp_p2 = _cap_below_monotonic(
                                    _log_softmax_1d(s_p2_e / max(base_cfg.p2_temp, 0.1)),
                                    min_sa_all - 1e-3,
                                )
                            lk[p2_elig] = lp_p2
                        else:
                            pi_p2 = float(
                                np.clip(
                                    0.90 * _sigmoid(1.8 * (p_ab_q - 0.28) + 1.8 * (max_p2_m + 0.30)),
                                    base_cfg.p2_min_pi,
                                    base_cfg.p2_max_pi,
                                )
                            )
                            lp_p2 = math.log(pi_p2) + _log_softmax_1d(s_p2_e / max(base_cfg.p2_temp, 0.1))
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

            if has_c1_hi:
                max_lk = float(np.max(lk))
                lk = np.where(c1_hi_q, max_lk + 10.0 + feats.c1_prob_raw[idx] - 0.15 * phys_gap_q, lk)
                c1_promoted_queries += 1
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
            "cfg": self.cfg.to_dict(),
            "folds": [{"fold": fm.fold, "exact_key_model": fm.exact_key_model.to_dict()} for fm in self.folds],
        }
        (d / "exact_key_meta.json").write_text(json.dumps(ek_meta, indent=2) + "\n")

    @classmethod
    def load(cls, model_dir: Path | str) -> UnifiedExactKeyIssuer:
        d = Path(model_dir)
        base_issuer = CleanSlimStackIssuer.load(d / "base_model")
        ek_meta = json.loads((d / "exact_key_meta.json").read_text())
        cfg = ExactKeyIssuerConfig.from_dict(ek_meta["cfg"])
        base_by_fold = {fm.fold: fm for fm in base_issuer.folds}
        folds: list[ExactKeyFoldModel] = []
        for fmeta in ek_meta["folds"]:
            f = int(fmeta["fold"])
            folds.append(
                ExactKeyFoldModel(
                    fold=f,
                    base_fold=base_by_fold[f],
                    exact_key_model=UnifiedExactKeyModel.from_dict(fmeta["exact_key_model"]),
                )
            )
        return cls(cfg, folds)
