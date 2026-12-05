"""Clean, auditable Top-25 Displacement Policy sitting strictly between `score_bundle` and `issue_top25_from_scores`.

Architectural principle (`v14-specworld-clean-issuer`):
  - `score_bundle` (`v13-v8contract`: PurePhysics + native WF Arm1 + frozen `v8` Arm2) runs UNMODIFIED on the
    Stage-A slate so `Arm2` `pi(q)` and within-channel `w_c2` balance can NEVER silently drift or collapse.
  - This module applies explicit, calibrated, per-query auditable Top-25 displacement rules for:
      1. `C1BagGraphMatcher v4` exact-match promotions (Tier-1 Rank-1, Tier-2 bounded Rank-2 with physics floor),
      2. Calibrated Pass-2 C3 writers (`IsoRefine v2 + Modular NP v2 + SpecGen v4`, source=`pass2_c3`) and
         `SpecWorld GraphCompletionDecoder v2` (source=`gc_v2`), gated strictly by a RAG-free DB-only C3 gate
         and scored on pairwise per-query pure physics (zero `_center_global_scale` cohort drift!).
  - Returns `(out_slots, out_scores, key_map, audit)` where feeding `(out_slots, out_scores)` straight into
    `issue_top25_from_scores` emits the EXACT policy-ordered Top-25 distinct `metric_key` list, while queries
    with 0 displacements preserve `base_scores` bit-for-bit (`0.0 ULP`).

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.board_gate import BoardGateConfig, compute_board_w1_weights
from casmi.v8_unify.pass2_clean import P2_PHYS_Z_PREFIX, shared_engine_physics_margin
from casmi.v8_unify.replay import resolve_metric_keys

DEFAULT_C3_GATE_FEATURES: tuple[str, ...] = (
    "mem_ent",
    "u_m1_margin_z",
    "s2_m1_margin_z",
    "c1_m1_prob",
)

DEFAULT_P2_DISP_FEATURES: tuple[str, ...] = (
    "mem_ent",
    "u_m1_margin_z",
    "s2_m1_margin_z",
    "c1_m1_prob",
    "h1_vs_mmax_phys",
    "h1_margin_phys",
    "h1_fh_gap",
)

# Canonical base-channel tags for auditable displacement telemetry
SRC_MEM = "mem"
SRC_EDIT = "edit_stagea"
SRC_WRI = "wri_stagea"
SRC_PASS2_C3 = "pass2_c3"
SRC_GC_V2 = "gc_v2"


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))


@dataclass(frozen=True)
class Top25DisplacementConfig:
    """JSON-serializable configuration for the auditable `v14` Top-25 Displacement Policy."""

    enabled: bool = True
    k: int = 25

    # --- Channel 1: C1BagGraphMatcher v4 exact-match promotion ---
    c1_enabled: bool = True
    c1_min_peaks: int = 2
    c1_rank1_thresh: float = 0.80
    c1_rank1_min_phys_z: float = -2.5
    c1_slot2_thresh: float = 0.65
    c1_slot2_rank: int = 2
    c1_slot2_min_phys_z: float = -1.0
    c1_max_promote_per_query: int = 2
    c1_exclude_pass2_prob: float = 0.80
    c1_gate_exact_eligible: bool = True
    c1_gate_exact_prob: float = 0.80
    c1_pinned_corpus: str | None = None
    c1_pinned_corpus_structures_sha256: str | None = None
    c1_pinned_corpus_spectra_meta_sha256: str | None = None
    c1_pinned_corpus_spectra_store_sha256: dict[str, str] | None = None

    # --- Channel 2: Strictly RAG-free DB-only C3 Gate ---
    pass2_enabled: bool = True
    c3_gate_features: tuple[str, ...] = DEFAULT_C3_GATE_FEATURES
    c3_gate_bias: float = -2.20
    c3_gate_weights: tuple[float, ...] = (0.80, -0.35, -0.25, -1.50)
    c3_gate_min_prob: float = 0.22
    c3_gate_max_frac: float = 0.40

    # --- Channel 2: Calibrated Pass-2 C3 + GC v3 Displacement Rules ---
    p2_merge_mode: str = "bayes"  # "bayes" (exact Bayes-posterior slot merge) or "interleave"
    p2_feature_names: tuple[str, ...] = DEFAULT_P2_DISP_FEATURES
    p2_bias: float = -1.92
    p2_weights: tuple[float, ...] = ()
    p2_w_fh_hyp: float = 0.25
    p2_tau_h: float = 0.383
    p2_p_in_h: float = 0.65
    p2_min_h1_vs_mmax: float = -0.50
    p2_cand_min_vs_mmax: float = -1.25
    p2_rank1_thresh: float = 0.67
    p2_rank1_min_margin: float = 0.65
    p2_protect_stagea_top1_writer: bool = True
    p2_old_writer_override_margin: float = 1.50
    p2_top3_thresh: float = 0.45
    p2_top3_min_margin: float = 0.25
    p2_insert_thresh: float = 0.25
    p2_max_slots_db_present: int = 10
    p2_max_slots_empty_db: int = 25
    p2_min_start_rank_mid: int = 8
    p2_min_start_rank_tail: int = 12
    p2_high_conf_2to1_thresh: float = 0.80
    p2_protect_stagea_writers_in_top25: bool = True
    gc_v2_reserve_slot: bool = True
    gc_v2_reserve_min_alloc: int = 4
    gc_v2_reserve_min_phys_gap: float = -1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Top25DisplacementConfig:
        valid = {
            k: tuple(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)
            for k, v in d.items()
            if k in cls.__dataclass_fields__
        }
        return cls(**valid)


def compute_clean_c3_gate_features(
    slots: pl.DataFrame,
    base_scores: np.ndarray,
    *,
    c1_df: pl.DataFrame | None = None,
    phys_scores: np.ndarray | None = None,
    u_member_scores: np.ndarray | None = None,
    c1_min_peaks: int = 2,
    key_map: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Compute strictly scale-invariant, RAG-free query-level DB uncertainty features from Pass-1.

    Features:
      - `m_cnt`: count of DB member rows (`member & ~written`)
      - `mem_ent`: Shannon entropy of softmax over top-25 DB member scores (scale-invariant)
      - `u_m1_margin_z`: `(m1 - m2) / sd(top25)` on `u_member` (or `base_scores`), clipped `[0, 4]`
      - `s2_m1_margin_z`: `(m1_s2 - m2_s2) / sd(s2)` on DB members, clipped `[0, 4]`
      - `c1_m1_prob`: max `c1_prob` among DB members with `c1_max_n_matched >= c1_min_peaks`
      - `e2e_p_absent_c`: `clip(e2e_p_absent, 0, 1) - 0.5` (0.0 when absent)
      - `m_max_phys`: max `phys_scores` among DB members (for downstream Pass-2 comparison)
      - `m_mean_phys`, `m_sd_phys`: Pass-1 DB member mean/sd of `phys_scores`
    """
    schema = {
        "qid": pl.Int64,
        "m_cnt": pl.Int64,
        "mem_ent": pl.Float64,
        "u_m1_margin_z": pl.Float64,
        "s2_m1_margin_z": pl.Float64,
        "c1_m1_prob": pl.Float64,
        "e2e_p_absent_c": pl.Float64,
        "m_max_phys": pl.Float64,
        "m_mean_phys": pl.Float64,
        "m_sd_phys": pl.Float64,
    }
    if slots.is_empty():
        return pl.DataFrame(schema=schema)

    n = slots.height
    u_arr = np.asarray(u_member_scores if u_member_scores is not None else base_scores, dtype=np.float64)
    p_arr = np.asarray(phys_scores if phys_scores is not None else base_scores, dtype=np.float64)

    has_member = "member" in slots.columns
    has_written = "written" in slots.columns
    is_mem = (
        slots["member"].fill_null(False).to_numpy().astype(bool)
        if has_member
        else np.ones(n, dtype=bool)
    )
    if has_written:
        is_mem = is_mem & ~slots["written"].fill_null(False).to_numpy().astype(bool)

    s2_arr = (
        slots["s2"].cast(pl.Float64).fill_nan(None).to_numpy()
        if "s2" in slots.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    e2e_abs_arr = (
        slots["e2e_p_absent"].cast(pl.Float64).fill_nan(None).to_numpy()
        if "e2e_p_absent" in slots.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    # Resolve per-query max C1 prob STRICTLY over DB member rows (`is_mem`)!
    c1_max_by_q: dict[int, float] = {}
    if c1_df is not None and not c1_df.is_empty():
        id_c = "qid" if "qid" in c1_df.columns else "bag_id"
        k_c = "key" if "key" in c1_df.columns else ("metric_key" if "metric_key" in c1_df.columns else "ik14")
        nm_col = "c1_max_n_matched" if "c1_max_n_matched" in c1_df.columns else None
        filt = pl.col("c1_prob").cast(pl.Float64).is_finite()
        if nm_col is not None:
            filt = filt & (pl.col(nm_col).cast(pl.Int32).fill_null(0) >= int(c1_min_peaks))
        mem_slots = slots.filter(pl.Series(is_mem))
        if not mem_slots.is_empty():
            key_parts: list[pl.DataFrame] = []
            if "metric_key" in mem_slots.columns:
                key_parts.append(
                    mem_slots.select(
                        pl.col("qid").cast(pl.Int64),
                        pl.col("metric_key").cast(pl.String).alias("__mem_k"),
                    )
                )
            if "ik14" in mem_slots.columns:
                key_parts.append(
                    mem_slots.select(
                        pl.col("qid").cast(pl.Int64),
                        pl.col("ik14").cast(pl.String).alias("__mem_k"),
                    )
                )
            if key_map and "smiles" in mem_slots.columns:
                sm_col = mem_slots["smiles"].to_list()
                mk_res = [key_map.get(s, "") if s else "" for s in sm_col]
                if any(mk_res):
                    key_parts.append(
                        pl.DataFrame(
                            {
                                "qid": mem_slots["qid"].cast(pl.Int64),
                                "__mem_k": pl.Series(mk_res, dtype=pl.String),
                            }
                        )
                    )
            mem_keys = (
                pl.concat(key_parts, how="vertical")
                .filter(pl.col("__mem_k").is_not_null() & (pl.col("__mem_k").str.len_bytes() > 0))
                .unique()
            )
            agg_c1 = (
                c1_df.filter(filt)
                .select(
                    pl.col(id_c).cast(pl.Int64).alias("qid"),
                    pl.col(k_c).cast(pl.String).alias("__mem_k"),
                    pl.col("c1_prob").cast(pl.Float64).alias("__c1"),
                )
                .join(mem_keys, on=["qid", "__mem_k"], how="semi")
                .group_by("qid")
                .agg(pl.col("__c1").max())
            )
            for qv, cv in agg_c1.iter_rows():
                c1_max_by_q[int(qv)] = float(np.clip(cv, 0.0, 1.0))
    elif "c1_prob" in slots.columns:
        c1_p = slots["c1_prob"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        if "c1_max_n_matched" in slots.columns:
            c1_nm = slots["c1_max_n_matched"].cast(pl.Int32).fill_null(0).to_numpy()
            c1_p = np.where(c1_nm >= int(c1_min_peaks), c1_p, 0.0)
        q_arr_tmp = slots["qid"].cast(pl.Int64).to_numpy()
        for qv, cv, im in zip(q_arr_tmp, c1_p, is_mem, strict=True):
            if im and cv > c1_max_by_q.get(int(qv), 0.0):
                c1_max_by_q[int(qv)] = float(np.clip(cv, 0.0, 1.0))

    qids_all = slots["qid"].cast(pl.Int64).to_numpy()
    order = np.argsort(qids_all, kind="mergesort")
    q_s = qids_all[order]
    im_s = is_mem[order]
    u_s = u_arr[order]
    p_s = p_arr[order]
    s2_s = s2_arr[order]
    ea_s = e2e_abs_arr[order]

    out_q: list[int] = []
    out_mcnt: list[int] = []
    out_ent: list[float] = []
    out_umz: list[float] = []
    out_s2z: list[float] = []
    out_c1: list[float] = []
    out_ea: list[float] = []
    out_pmax: list[float] = []
    out_pmean: list[float] = []
    out_psd: list[float] = []

    i = 0
    while i < n:
        j = i + 1
        qi = int(q_s[i])
        while j < n and int(q_s[j]) == qi:
            j += 1
        seg_m = im_s[i:j]
        m_cnt = int(seg_m.sum())
        ea_seg = ea_s[i:j]
        ea_fin = ea_seg[np.isfinite(ea_seg)]
        ea_c = float(np.clip(ea_fin[0], 0.0, 1.0) - 0.5) if len(ea_fin) else 0.0
        c1_v = c1_max_by_q.get(qi, 0.0)

        if m_cnt == 0:
            ent = math.log(25.0)
            umz = 0.0
            s2z = 0.0
            pmax = 0.0
            pmean = 0.0
            psd = 1.0
        else:
            um = u_s[i:j][seg_m]
            um = um[np.isfinite(um)]
            if len(um) >= 2:
                um_desc = np.sort(um)[::-1][:25]
                sd_u = float(np.std(um_desc, ddof=1)) if len(um_desc) > 1 else 1.0
                if not np.isfinite(sd_u) or sd_u < 1e-6:
                    sd_u = 1.0
                umz = float(np.clip((um_desc[0] - um_desc[1]) / sd_u, 0.0, 4.0))
                z_u = (um_desc - um_desc[0]) / sd_u
                ez = np.exp(np.clip(z_u, -30.0, 0.0))
                pr = ez / max(float(ez.sum()), 1e-12)
                ent = float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0))))
            else:
                umz = 0.0
                ent = 0.0

            s2m = s2_s[i:j][seg_m]
            s2m = s2m[np.isfinite(s2m)]
            if len(s2m) >= 2:
                s2_desc = np.sort(s2m)[::-1]
                sd_s2 = float(np.std(s2_desc[:25], ddof=1)) if len(s2_desc[:25]) > 1 else 1.0
                if not np.isfinite(sd_s2) or sd_s2 < 1e-6:
                    sd_s2 = 1.0
                s2z = float(np.clip((s2_desc[0] - s2_desc[1]) / sd_s2, 0.0, 4.0))
            else:
                s2z = 0.0

            pm = p_s[i:j][seg_m]
            pm = pm[np.isfinite(pm)]
            if len(pm) >= 1:
                pmax = float(np.max(pm))
                pmean = float(np.mean(pm))
                psd = float(np.std(pm, ddof=1)) if len(pm) >= 2 else 1.0
                psd = 1.0 if not np.isfinite(psd) else max(psd, 0.25)
            else:
                pmax, pmean, psd = 0.0, 0.0, 1.0

        out_q.append(qi)
        out_mcnt.append(m_cnt)
        out_ent.append(ent)
        out_umz.append(umz)
        out_s2z.append(s2z)
        out_c1.append(c1_v)
        out_ea.append(ea_c)
        out_pmax.append(pmax)
        out_pmean.append(pmean)
        out_psd.append(psd)
        i = j

    return pl.DataFrame(
        {
            "qid": pl.Series(out_q, dtype=pl.Int64),
            "m_cnt": pl.Series(out_mcnt, dtype=pl.Int64),
            "mem_ent": pl.Series(out_ent, dtype=pl.Float64),
            "u_m1_margin_z": pl.Series(out_umz, dtype=pl.Float64),
            "s2_m1_margin_z": pl.Series(out_s2z, dtype=pl.Float64),
            "c1_m1_prob": pl.Series(out_c1, dtype=pl.Float64),
            "e2e_p_absent_c": pl.Series(out_ea, dtype=pl.Float64),
            "m_max_phys": pl.Series(out_pmax, dtype=pl.Float64),
            "m_mean_phys": pl.Series(out_pmean, dtype=pl.Float64),
            "m_sd_phys": pl.Series(out_psd, dtype=pl.Float64),
        }
    )


def fit_clean_c3_gate_model(
    q_feats: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    protocol_meta: pl.DataFrame | None = None,
    feature_names: Sequence[str] = DEFAULT_C3_GATE_FEATURES,
    board_cfg: BoardGateConfig | None = None,
    l2: float = 0.01,
) -> tuple[float, tuple[float, ...], tuple[str, ...]]:
    """Fit monotone board-weighted RAG-free DB-only C3 gate strictly on W1 training folds."""
    bcfg = board_cfg if board_cfg is not None else BoardGateConfig()
    j = owners.select("qid", "cls").join(q_feats, on="qid", how="left", maintain_order="left")
    active = tuple(c for c in feature_names if c in j.columns)
    X = np.column_stack([
        np.nan_to_num(j[c].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), nan=0.0)
        for c in active
    ])
    y = (j["cls"] == "C3").to_numpy().astype(np.float64)
    qw = compute_board_w1_weights(owners, protocol_meta, cfg=bcfg)

    bounds: list[tuple[float, float]] = [(-5.0, 2.0)]
    for nm in active:
        if nm in ("u_m1_margin_z", "s2_m1_margin_z", "c1_m1_prob"):
            bounds.append((-4.0, 0.0))
        else:
            bounds.append((0.0, 4.0))

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(p[0] + X @ p[1:], -25.0, 25.0)
        pr = _sigmoid(z)
        nll = -float(
            np.sum(
                qw
                * (
                    y * np.log(np.clip(pr, 1e-12, 1.0))
                    + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))
                )
            )
        )
        err = qw * (pr - y)
        loss = nll + 0.5 * l2 * float(np.dot(p[1:], p[1:]))
        grad = np.concatenate([[float(err.sum())], X.T @ err + l2 * p[1:]])
        return loss, grad

    res = minimize(obj, np.zeros(1 + len(active), dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)
    return float(res.x[0]), tuple(float(v) for v in res.x[1:]), active


def predict_clean_c3_gate(
    q_feats: pl.DataFrame,
    cfg: Top25DisplacementConfig,
    *,
    all_qids: Sequence[int] | None = None,
    max_frac_override: float | None = None,
) -> tuple[list[int], pl.DataFrame, dict[str, Any]]:
    """Select queries for Pass-2 C3 + `GraphCompletionDecoder v2` using strictly RAG-free DB features."""
    if all_qids is not None:
        q_uni = sorted({int(q) for q in all_qids})
    elif not q_feats.is_empty():
        q_uni = sorted({int(q) for q in q_feats["qid"].unique().to_list()})
    else:
        q_uni = []
    if not q_uni:
        empty = pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "m_cnt": pl.Int64,
                "p_absent_db": pl.Float64,
                "c1_m1_prob": pl.Float64,
                "is_gated": pl.Boolean,
                "gate_reason": pl.String,
            }
        )
        return [], empty, {"n_total": 0, "n_gated": 0, "n_empty_db": 0, "gate_frac": 0.0}

    base_q = pl.DataFrame({"qid": pl.Series(q_uni, dtype=pl.Int64)})
    df = base_q.join(q_feats, on="qid", how="left", maintain_order="left")
    m_cnt = df["m_cnt"].fill_null(0).to_numpy().astype(np.int64)
    c1_p = df["c1_m1_prob"].fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)

    if cfg.c3_gate_features and cfg.c3_gate_weights:
        X = np.column_stack([
            np.nan_to_num(
                df[c].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), nan=0.0
            )
            if c in df.columns
            else np.zeros(df.height, dtype=np.float64)
            for c in cfg.c3_gate_features
        ])
        w = np.asarray(cfg.c3_gate_weights, dtype=np.float64)
        z = np.clip(float(cfg.c3_gate_bias) + X @ w, -25.0, 25.0)
    else:
        z = np.full(df.height, float(cfg.c3_gate_bias), dtype=np.float64)
    p_db = np.where(m_cnt == 0, 1.0 - 1e-6, np.clip(_sigmoid(z), 1e-6, 1.0 - 1e-6))

    n_tot = len(q_uni)
    eff_max_frac = float(cfg.c3_gate_max_frac if max_frac_override is None else max_frac_override)
    cap_non_empty = int(math.floor(eff_max_frac * n_tot + 1e-9))

    is_gated = np.zeros(n_tot, dtype=bool)
    reasons = ["skip"] * n_tot
    for i in range(n_tot):
        if m_cnt[i] == 0:
            is_gated[i] = True
            reasons[i] = "empty_db"
        elif c1_p[i] >= float(cfg.c1_exclude_pass2_prob):
            reasons[i] = "c1_excluded"

    elig_idx = [
        i
        for i in range(n_tot)
        if (m_cnt[i] > 0)
        and (c1_p[i] < float(cfg.c1_exclude_pass2_prob))
        and (p_db[i] >= float(cfg.c3_gate_min_prob))
    ]
    elig_idx.sort(key=lambda i: (-float(p_db[i]), int(q_uni[i])))
    for i in elig_idx[: max(0, cap_non_empty)]:
        is_gated[i] = True
        reasons[i] = "db_prob"

    gated_qids = sorted(int(q_uni[i]) for i in range(n_tot) if is_gated[i])
    out_df = pl.DataFrame(
        {
            "qid": pl.Series(q_uni, dtype=pl.Int64),
            "m_cnt": pl.Series(m_cnt, dtype=pl.Int64),
            "p_absent_db": pl.Series(p_db, dtype=pl.Float64),
            "c1_m1_prob": pl.Series(c1_p, dtype=pl.Float64),
            "is_gated": pl.Series(is_gated, dtype=pl.Boolean),
            "gate_reason": pl.Series(reasons, dtype=pl.String),
        }
    )
    tel = {
        "n_total": n_tot,
        "n_gated": len(gated_qids),
        "n_empty_db": int((m_cnt == 0).sum()),
        "n_c1_excluded": int(sum(1 for r in reasons if r == "c1_excluded")),
        "gate_frac": round(len(gated_qids) / max(1, n_tot), 4),
    }
    return gated_qids, out_df, tel


def fit_pass2_displacement_model(
    q_feats_with_p2: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    protocol_meta: pl.DataFrame | None = None,
    feature_names: Sequence[str] = DEFAULT_P2_DISP_FEATURES,
    board_cfg: BoardGateConfig | None = None,
    l2: float = 0.01,
    c3_prior_scale: float = 1.0,
) -> tuple[float, tuple[float, ...], tuple[str, ...]]:
    """Fit monotone board-weighted Pass-2 displacement probability `P_disp(q)` strictly on W1 folds."""
    bcfg = board_cfg if board_cfg is not None else BoardGateConfig()
    ow_cols = [c for c in ("qid", "cls", "pool", "family") if c in owners.columns]
    j = owners.select(ow_cols).join(q_feats_with_p2, on="qid", how="inner", maintain_order="left")
    active = tuple(c for c in feature_names if c in j.columns)
    X = np.column_stack([
        np.nan_to_num(j[c].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), nan=0.0)
        for c in active
    ])
    y = (j["cls"] == "C3").to_numpy().astype(np.float64)
    qw = compute_board_w1_weights(j.select(ow_cols), protocol_meta, cfg=bcfg)
    if c3_prior_scale != 1.0:
        qw = np.where(y > 0.5, qw * float(c3_prior_scale), qw)
        qw = qw / max(float(qw.sum()), 1e-12)

    bounds: list[tuple[float, float]] = [(-5.0, 2.0)]
    for nm in active:
        if nm in ("u_m1_margin_z", "s2_m1_margin_z", "c1_m1_prob"):
            bounds.append((-4.0, 0.0))
        else:
            bounds.append((0.0, 4.0))

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(p[0] + X @ p[1:], -25.0, 25.0)
        pr = _sigmoid(z)
        nll = -float(
            np.sum(
                qw
                * (
                    y * np.log(np.clip(pr, 1e-12, 1.0))
                    + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))
                )
            )
        )
        err = qw * (pr - y)
        loss = nll + 0.5 * l2 * float(np.dot(p[1:], p[1:]))
        grad = np.concatenate([[float(err.sum())], X.T @ err + l2 * p[1:]])
        return loss, grad

    res = minimize(obj, np.zeros(1 + len(active), dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)
    return float(res.x[0]), tuple(float(v) for v in res.x[1:]), active


def _row_base_source(member: bool, written: bool) -> str:
    if written:
        return SRC_WRI
    if member:
        return SRC_MEM
    return SRC_EDIT


def _compute_p2_disp_prob(feat_row: dict[str, float], cfg: Top25DisplacementConfig) -> float:
    if not cfg.p2_feature_names or not cfg.p2_weights:
        # Fallback to DB gate + physics margin sigmoid when weights are unset
        z = (
            float(cfg.p2_bias)
            + 0.45 * feat_row.get("mem_ent", 0.0)
            - 0.30 * feat_row.get("u_m1_margin_z", 0.0)
            - 0.25 * feat_row.get("s2_m1_margin_z", 0.0)
            - 1.50 * feat_row.get("c1_m1_prob", 0.0)
            + 0.40 * feat_row.get("e2e_p_absent_c", 0.0)
            + 0.65 * feat_row.get("h1_vs_mmax_phys", 0.0)
            + 0.25 * feat_row.get("h1_margin_phys", 0.0)
            + 0.25 * feat_row.get("h1_fh_gap", 0.0)
        )
        return float(np.clip(_sigmoid(z), 1e-6, 1.0 - 1e-6))
    z = float(cfg.p2_bias)
    for fn, w in zip(cfg.p2_feature_names, cfg.p2_weights, strict=True):
        v = float(feat_row.get(fn, 0.0))
        if np.isfinite(v):
            z += float(w) * v
    return float(np.clip(_sigmoid(z), 1e-6, 1.0 - 1e-6))


def _max_pass2_interleave_capacity(
    rem_slots: int,
    n_base_rem: int,
    *,
    two_to_one: bool = False,
) -> int:
    """Exact max number of Pass-2 items `_interleave_pass2_with_base` can place into `rem_slots`."""
    if rem_slots <= 0:
        return 0
    if n_base_rem <= 0:
        return rem_slots
    p2_slots = 0
    b_used = 0
    step = 0
    while (p2_slots + b_used) < rem_slots:
        want_p2 = (b_used >= n_base_rem) or (two_to_one and (step % 3 != 2)) or ((not two_to_one) and (step % 2 == 0))
        if want_p2:
            p2_slots += 1
        else:
            b_used += 1
        step += 1
    return p2_slots


def _interleave_pass2_with_base(
    base_list: list[tuple[str, str, str, int]],
    p2_list: list[tuple[str, str, str, float]],
    *,
    k: int,
    start_rank: int,
    k_alloc: int,
    two_to_one: bool = False,
    protect_stagea_writers: bool = False,
) -> list[tuple[str, str, str, int | float, bool]]:
    """Merge `base_list` `[(mk, smi, src, base_rk)]` and `p2_list` `[(mk, smi, src, score)]` cleanly.

    Returns list of `(mk, smi, src, meta_val, is_p2)` of length `<= k` with strictly distinct `mk`.
    - Prefix `base_list[:start_rank-1]` stays strictly untouched!
    - From `start_rank` onward, interleaves `p2_list[:k_alloc]` with remaining `base_list`
      (1:1 alternating, or 2:1 when `two_to_one=True` for ultra-high-confidence C3 / empty-DB),
      minimizing worst-case C2 harm while capturing full Top-1..Top-5 C3 MRR!
    - When `protect_stagea_writers=True` and base items would be evicted at the Top-25 tail,
      preserves Stage-A `SRC_WRI` items ahead of evicted non-writer tail items.
    """
    out: list[tuple[str, str, str, int | float, bool]] = []
    seen: set[str] = set()

    prefix_n = max(0, min(len(base_list), int(start_rank) - 1))
    for mk, smi, src, brk in base_list[:prefix_n]:
        if mk not in seen:
            seen.add(mk)
            out.append((mk, smi, src, brk, False))
            if len(out) == k:
                return out

    b_rem = [(mk, smi, src, brk) for mk, smi, src, brk in base_list[prefix_n:] if mk not in seen]
    p_rem = [(mk, smi, src, sc) for mk, smi, src, sc in p2_list if mk not in seen][: max(0, int(k_alloc))]

    if protect_stagea_writers and p_rem and b_rem:
        rem_cap = k - len(out)
        n_p2_actual = min(len(p_rem), _max_pass2_interleave_capacity(rem_cap, len(b_rem), two_to_one=two_to_one))
        n_base_keep = max(0, rem_cap - n_p2_actual)
        if n_base_keep < len(b_rem):
            wri_idxs = [idx for idx, item in enumerate(b_rem) if item[2] == SRC_WRI]
            if len(wri_idxs) >= n_base_keep:
                keep_idxs = set(wri_idxs[:n_base_keep])
            else:
                keep_idxs = set(wri_idxs)
                rem_non_wri = n_base_keep - len(keep_idxs)
                for idx, item in enumerate(b_rem):
                    if rem_non_wri <= 0:
                        break
                    if item[2] != SRC_WRI:
                        keep_idxs.add(idx)
                        rem_non_wri -= 1
            b_rem = [b_rem[idx] for idx in sorted(keep_idxs)]

    bi = 0
    pi = 0
    step = 0
    while len(out) < k and (bi < len(b_rem) or pi < len(p_rem)):
        want_p2 = (pi < len(p_rem)) and (
            (bi >= len(b_rem))
            or (two_to_one and (step % 3 != 2))
            or ((not two_to_one) and (step % 2 == 0))
        )
        if want_p2:
            mk, smi, src, sc = p_rem[pi]
            pi += 1
            if mk not in seen:
                seen.add(mk)
                out.append((mk, smi, src, sc, True))
        else:
            mk, smi, src, brk = b_rem[bi]
            bi += 1
            if mk not in seen:
                seen.add(mk)
                out.append((mk, smi, src, brk, False))
        step += 1
    return out


def apply_top25_displacement_policy(
    slots: pl.DataFrame,
    base_scores: np.ndarray,
    policy: Top25DisplacementConfig,
    *,
    base_diag: dict[str, Any] | None = None,
    c1_df: pl.DataFrame | None = None,
    pass2_cands: pl.DataFrame | None = None,
    phys_scores: np.ndarray | None = None,
    slot_phys_z: pl.DataFrame | None = None,
    u_member_scores: np.ndarray | None = None,
    key_map: dict[str, str] | None = None,
    workers: int = 1,
    include_per_query_audit: bool = False,
    active_qids: Sequence[int] | None = None,
    upstream_processed_qids: Sequence[int] | None = None,
) -> tuple[pl.DataFrame, np.ndarray, dict[str, str], dict[str, Any]]:
    """Apply the auditable `Top25DisplacementPolicy` strictly between `score_bundle` and `issue_top25_from_scores`.

    Parameters
    ----------
    slots:
        Stage-A `slot_fill` DataFrame (`qid`, `ik14`, `smiles`, `member`, `written`, ...).
    base_scores:
        Per-row score vector returned by unmodified `score_bundle(slots, bundle, sf_w, arm="arm2")`.
    policy:
        `Top25DisplacementConfig`. When `policy.enabled=False`, returns `(slots, base_scores, km, audit)`
        with exact `0.0 ULP` preservation.
    c1_df:
        Optional DataFrame with `(qid/bag_id, key/ik14, c1_prob, c1_max_n_matched)` from `C1BagGraphMatcher v4`.
        If None, reads `c1_prob` and `c1_max_n_matched` directly from `slots` when present.
    pass2_cands:
        Optional DataFrame of Pass-2 novel candidates with columns:
        `qid`, `ik14`, `smiles`, `metric_key` (optional), `source` (`"pass2_c3"` or `"gc_v2"`),
        `p2_phys_score` (on the SAME physical scale as `phys_scores` or already standardized per query),
        and optional `fh_gap` (0.0 if absent).
    phys_scores:
        Optional per-row pure-physics scores on `slots` (aligned to `pass2_cands["p2_phys_score"]`).
    u_member_scores:
        Optional per-row Arm1 member scores on `slots` for scale-invariant `mem_ent` & `u_m1_margin_z`.

    Returns
    -------
    `(out_slots, out_scores, key_map, audit_dict)`
        Feeding `(out_slots, out_scores, key_map)` into `issue_top25_from_scores` emits the exact
        policy-ordered Top-25 with zero duplicate `metric_key`s and exact `0.0 ULP` no-op on untouched queries.
    """
    assert_no_forbidden_features(slots.columns, context="top25-displacement-slots")
    if pass2_cands is not None and not pass2_cands.is_empty():
        assert_no_forbidden_features(pass2_cands.columns, context="top25-displacement-pass2")

    base_arr = np.asarray(base_scores, dtype=np.float64)
    if len(base_arr) != slots.height:
        raise ValueError(f"base_scores length {len(base_arr)} != slots height {slots.height}")

    km: dict[str, str] = {} if key_map is None else dict(key_map)
    k_top = int(policy.k)

    # Resolve metric_keys once for top-head of slots + any C1 / Pass-2 candidates
    need_smis: set[str] = set()
    if not slots.is_empty():
        # Include top-60 per query by base_scores plus any C1-active candidates
        tmp_ord = (
            slots.select("qid", "ik14", "smiles")
            .with_columns(pl.Series("__bs", base_arr).fill_nan(None))
            .sort(["qid", "__bs", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(max(60, k_top * 3))
        )
        need_smis.update(s for s in tmp_ord["smiles"].to_list() if s)
    if pass2_cands is not None and not pass2_cands.is_empty():
        need_smis.update(s for s in pass2_cands["smiles"].to_list() if s)
    if need_smis:
        km = resolve_metric_keys(sorted(need_smis), km, workers=workers)

    # Build C1 lookup: (qid, key) -> (c1_prob, c1_max_n_matched)
    c1_map: dict[tuple[int, str], tuple[float, int]] = {}
    if policy.enabled and policy.c1_enabled:
        if c1_df is not None and not c1_df.is_empty():
            id_c = "qid" if "qid" in c1_df.columns else "bag_id"
            k_c = "key" if "key" in c1_df.columns else ("metric_key" if "metric_key" in c1_df.columns else "ik14")
            nm_c = "c1_max_n_matched" if "c1_max_n_matched" in c1_df.columns else None
            sel = [
                pl.col(id_c).cast(pl.Int64).alias("qid"),
                pl.col(k_c).cast(pl.String).alias("key"),
                pl.col("c1_prob").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("p"),
                (
                    pl.col(nm_c).cast(pl.Int32).fill_null(0).alias("nm")
                    if nm_c is not None
                    else pl.lit(policy.c1_min_peaks, dtype=pl.Int32).alias("nm")
                ),
            ]
            for qv, kv, pv, nmv in c1_df.select(sel).iter_rows():
                if not kv or pv <= 0.0:
                    continue
                pair = (int(qv), str(kv))
                prev = c1_map.get(pair)
                if prev is None or (pv, nmv) > prev:
                    c1_map[pair] = (float(pv), int(nmv))
        elif "c1_prob" in slots.columns and not slots.is_empty():
            p_arr_c1 = slots["c1_prob"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
            nm_arr_c1 = (
                slots["c1_max_n_matched"].cast(pl.Int32).fill_null(0).to_numpy()
                if "c1_max_n_matched" in slots.columns
                else np.full(slots.height, int(policy.c1_min_peaks), dtype=np.int32)
            )
            q_arr_c1 = slots["qid"].cast(pl.Int64).to_numpy()
            ik_list_c1 = slots["ik14"].cast(pl.String).to_list()
            sm_list_c1 = slots["smiles"].cast(pl.String).to_list()
            hi_idx = np.flatnonzero((p_arr_c1 >= min(policy.c1_rank1_thresh, policy.c1_slot2_thresh)) & (nm_arr_c1 >= policy.c1_min_peaks))
            if len(hi_idx):
                extra_sm = [sm_list_c1[idx] for idx in hi_idx if sm_list_c1[idx] and sm_list_c1[idx] not in km]
                if extra_sm:
                    km = resolve_metric_keys(extra_sm, km, workers=workers)
                for idx in hi_idx:
                    qv = int(q_arr_c1[idx])
                    pv = float(p_arr_c1[idx])
                    nmv = int(nm_arr_c1[idx])
                    for kv in (km.get(sm_list_c1[idx], ""), ik_list_c1[idx]):
                        if kv:
                            pair = (qv, kv)
                            prev = c1_map.get(pair)
                            if prev is None or (pv, nmv) > prev:
                                c1_map[pair] = (pv, nmv)

    # Precompute per-query RAG-free DB features
    q_feats_df = compute_clean_c3_gate_features(
        slots,
        base_arr,
        c1_df=c1_df,
        phys_scores=phys_scores,
        u_member_scores=u_member_scores,
        c1_min_peaks=int(policy.c1_min_peaks),
        key_map=km,
    )
    q_feats_map: dict[int, dict[str, float]] = {
        int(row["qid"]): {col: float(row[col]) for col in q_feats_df.columns if col != "qid"}
        for row in q_feats_df.iter_rows(named=True)
    }

    # Extract per-engine anchored z-scores (`p2_phys_z_*`) when present so Rank-1 protection and
    # takeover checks compare STRICTLY over the shared finite engine subset present on BOTH rows!
    slots_z_src = slot_phys_z if slot_phys_z is not None else slots
    if slots_z_src.height != slots.height:
        raise ValueError(f"slot_phys_z height {slots_z_src.height} != slots height {slots.height}")
    slot_z_cols = [c for c in slots_z_src.columns if c.startswith(P2_PHYS_Z_PREFIX)]
    p2_z_cols = (
        [c for c in pass2_cands.columns if c.startswith(P2_PHYS_Z_PREFIX)]
        if (pass2_cands is not None and not pass2_cands.is_empty())
        else []
    )
    use_shared_engine_z = bool(slot_z_cols or p2_z_cols)
    slot_z_arrays: dict[str, np.ndarray] = {
        c.removeprefix(P2_PHYS_Z_PREFIX): slots_z_src[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        for c in slot_z_cols
    }

    def _slot_engine_z(row_idx: int | None) -> dict[str, float]:
        if row_idx is None or not slot_z_arrays:
            return {}
        out_z: dict[str, float] = {}
        for eng_name, arr_z in slot_z_arrays.items():
            val = float(arr_z[row_idx])
            if math.isfinite(val):
                out_z[eng_name] = val
        return out_z

    def _comparative_physics_margin(
        challenger_phys: float | None,
        challenger_z: dict[str, float] | None,
        incumbent_row: int | None,
        incumbent_phys: float | None,
    ) -> float | None:
        if use_shared_engine_z:
            inc_z = _slot_engine_z(incumbent_row)
            margin, _shared = shared_engine_physics_margin(challenger_z, inc_z)
            return margin
        if (
            challenger_phys is None
            or incumbent_phys is None
            or not (math.isfinite(challenger_phys) and math.isfinite(incumbent_phys))
        ):
            return None
        return float(challenger_phys - incumbent_phys)

    # Group Pass-2 candidates by qid (strictly canonical metric_key deduped per query!)
    # Reject ANY candidate with non-finite (NaN / Inf / None) physics score BEFORE arbitration!
    p2_by_q: dict[int, list[dict[str, Any]]] = {}
    n_p2_invalid_rejected = 0
    if policy.enabled and policy.pass2_enabled and pass2_cands is not None and not pass2_cands.is_empty():
        has_mk_p2 = "metric_key" in pass2_cands.columns
        has_src_p2 = "source" in pass2_cands.columns
        has_fh_p2 = "fh_gap" in pass2_cands.columns
        has_form_p2 = "formula" in pass2_cands.columns
        p2_score_col = next(
            (c for c in ("p2_phys_score", "p2_score", "score") if c in pass2_cands.columns),
            None,
        )
        if p2_score_col is None:
            raise ValueError(f"pass2_cands missing p2_phys_score/p2_score/score column: {pass2_cands.columns}")
        for row in pass2_cands.iter_rows(named=True):
            qi = int(row["qid"])
            smi = str(row["smiles"] or "")
            if not smi:
                continue
            raw_val = row[p2_score_col]
            if raw_val is None or not np.isfinite(float(raw_val)):
                n_p2_invalid_rejected += 1
                continue
            raw_sc = float(raw_val)
            mk = str(row["metric_key"]) if (has_mk_p2 and row["metric_key"]) else km.get(smi, "")
            if not mk:
                continue
            km[smi] = mk
            fh_g = float(row["fh_gap"]) if (has_fh_p2 and row["fh_gap"] is not None and np.isfinite(float(row["fh_gap"]))) else 0.0
            rank_sc = raw_sc + float(policy.p2_w_fh_hyp) * fh_g
            if not np.isfinite(rank_sc):
                n_p2_invalid_rejected += 1
                continue
            src_raw = str(row["source"] or SRC_PASS2_C3) if has_src_p2 else SRC_PASS2_C3
            src = SRC_GC_V2 if src_raw == SRC_GC_V2 else SRC_PASS2_C3
            eng_z_row: dict[str, float] = {}
            for zc in p2_z_cols:
                zv = row[zc]
                if zv is not None:
                    zf = float(zv)
                    if math.isfinite(zf):
                        eng_z_row[zc.removeprefix(P2_PHYS_Z_PREFIX)] = zf
            p2_by_q.setdefault(qi, []).append(
                {
                    "qid": qi,
                    "ik14": str(row["ik14"] or mk[:14]),
                    "smiles": smi,
                    "metric_key": mk,
                    "formula": str(row["formula"] or "") if has_form_p2 else "",
                    "source": src,
                    "p2_phys": raw_sc,
                    "engine_z": eng_z_row,
                    "fh_gap": fh_g,
                    "rank_score": rank_sc,
                }
            )

    # Index slots by qid
    n_slots = slots.height
    q_arr = slots["qid"].cast(pl.Int64).to_numpy() if n_slots else np.zeros(0, dtype=np.int64)
    ik_arr = slots["ik14"].cast(pl.String).to_list() if n_slots else []
    sm_arr = slots["smiles"].cast(pl.String).to_list() if n_slots else []
    mem_arr = (
        slots["member"].fill_null(False).to_numpy().astype(bool)
        if (n_slots and "member" in slots.columns)
        else np.ones(n_slots, dtype=bool)
    )
    wri_arr = (
        slots["written"].fill_null(False).to_numpy().astype(bool)
        if (n_slots and "written" in slots.columns)
        else np.zeros(n_slots, dtype=bool)
    )
    phys_arr = (
        np.asarray(phys_scores, dtype=np.float64)
        if phys_scores is not None
        else np.full(n_slots, np.nan, dtype=np.float64)
    )

    q_to_indices: dict[int, list[int]] = {}
    for idx_i, qi in enumerate(q_arr.tolist()):
        q_to_indices.setdefault(int(qi), []).append(idx_i)

    all_qid_set = set(q_to_indices.keys()) | set(p2_by_q.keys())
    if upstream_processed_qids is not None:
        all_qid_set |= {int(q) for q in upstream_processed_qids}
    elif active_qids is not None:
        all_qid_set |= {int(q) for q in active_qids}
    all_qids = sorted(all_qid_set)
    out_scores_base = base_arr.copy()
    appended_rows: list[dict[str, Any]] = []
    appended_scores: list[float] = []

    # Telemetry accumulators
    n_q = len(all_qids)
    n_processed_empty_q = 0
    disp_processed_qids: list[int] = []
    disp_empty_qids: list[int] = []
    tot_mem25 = 0
    tot_edit25 = 0
    tot_wri25 = 0
    tot_p2c3_25 = 0
    tot_gcv2_25 = 0
    r1_counts = {SRC_MEM: 0, SRC_EDIT: 0, SRC_WRI: 0, SRC_PASS2_C3: 0, SRC_GC_V2: 0, "c1_promoted": 0}
    n_base_wri_r1 = 0
    n_kept_wri_r1 = 0
    wri25_ret_fracs: list[float] = []
    n_c1_q = 0
    n_c1_r1 = 0
    n_c1_s2 = 0
    n_c1_from_out = 0
    n_p2_q = 0
    n_p2_r1 = 0
    n_p2_c3_entered = 0
    n_p2_gc_entered = 0
    c1_r1_disp_origin = {SRC_MEM: 0, SRC_EDIT: 0, SRC_WRI: 0, "none": 0}
    p2_r1_disp_origin = {SRC_MEM: 0, SRC_EDIT: 0, SRC_WRI: 0, "none": 0}
    top25_disp_origin = {SRC_MEM: 0, SRC_EDIT: 0, SRC_WRI: 0}
    per_q_audit: list[dict[str, Any]] = []

    # Helper to make sure any extra C1-candidate SMILES not in top-60 have metric_key resolved
    if policy.enabled and policy.c1_enabled and c1_map and n_slots:
        c1_q_set = {qv for qv, _ in c1_map}
        extra_c1_sm = [
            sm_arr[idx_i]
            for idx_i in range(n_slots)
            if int(q_arr[idx_i]) in c1_q_set and sm_arr[idx_i] and sm_arr[idx_i] not in km
        ]
        if extra_c1_sm:
            km = resolve_metric_keys(sorted(set(extra_c1_sm)), km, workers=workers)

    for qi in all_qids:
        idxs = q_to_indices.get(qi, [])
        # Exact base order: (base_score DESC [NaN/nonfinite last], ik14 ASC)
        if idxs:
            idxs_sorted = sorted(
                idxs,
                key=lambda r: (
                    0 if np.isfinite(base_arr[r]) else 1,
                    -float(base_arr[r]) if np.isfinite(base_arr[r]) else 0.0,
                    ik_arr[r],
                ),
            )
            # Ensure metric_key resolved for any query that needs >60 rows to reach k_top distinct keys
            missing_q_sm = [sm_arr[r] for r in idxs_sorted[: max(60, k_top * 3)] if sm_arr[r] and sm_arr[r] not in km]
            if missing_q_sm:
                km = resolve_metric_keys(missing_q_sm, km, workers=workers)
        else:
            idxs_sorted = []

        # Extract exact base Top-25 distinct metric_keys + map all query metric_keys -> best row index
        base_top: list[tuple[str, str, str, int, int]] = []  # (mk, smi, src, base_rk, row_idx)
        base_mk_to_row: dict[str, int] = {}
        seen_base: set[str] = set()
        for r in idxs_sorted:
            smi = sm_arr[r]
            if not smi:
                continue
            mk = km.get(smi, "")
            if not mk:
                # Escalate resolution if short of k_top
                if len(base_top) < k_top:
                    km = resolve_metric_keys([smi], km, workers=workers)
                    mk = km.get(smi, "")
                if not mk:
                    continue
            if mk not in base_mk_to_row:
                base_mk_to_row[mk] = r
            if mk not in seen_base and len(base_top) < k_top:
                seen_base.add(mk)
                src = _row_base_source(bool(mem_arr[r]), bool(wri_arr[r]))
                base_top.append((mk, smi, src, len(base_top) + 1, r))

        base_wri_mks = {x[0] for x in base_top if x[2] == SRC_WRI}
        base_top1_src = base_top[0][2] if base_top else "none"
        base_top1_mk = base_top[0][0] if base_top else ""

        if not policy.enabled:
            # Exact 0.0 ULP no-op + telemetry
            disp_processed_qids.append(qi)
            for _mk, _smi, src, _rk, _r in base_top:
                if src == SRC_MEM:
                    tot_mem25 += 1
                elif src == SRC_EDIT:
                    tot_edit25 += 1
                elif src == SRC_WRI:
                    tot_wri25 += 1
            if base_top:
                r1_counts[base_top1_src] = r1_counts.get(base_top1_src, 0) + 1
            else:
                n_processed_empty_q += 1
                disp_empty_qids.append(qi)
            if base_top1_src == SRC_WRI:
                n_base_wri_r1 += 1
                n_kept_wri_r1 += 1
            if base_wri_mks:
                wri25_ret_fracs.append(1.0)
            continue

        # Compute per-query physics stats on DB members for C1 non-contradiction & Pass-2 anchoring
        qf = q_feats_map.get(
            qi,
            {
                "m_cnt": 0.0,
                "mem_ent": math.log(25.0),
                "u_m1_margin_z": 0.0,
                "s2_m1_margin_z": 0.0,
                "c1_m1_prob": 0.0,
                "e2e_p_absent_c": 0.0,
                "m_max_phys": 0.0,
                "m_mean_phys": 0.0,
                "m_sd_phys": 1.0,
            },
        )
        m_mean_p = float(qf["m_mean_phys"])
        m_sd_p = max(float(qf["m_sd_phys"]), 0.25)
        m_max_p = float(qf["m_max_phys"])
        has_db_phys = phys_scores is not None and any(
            bool(mem_arr[r]) and not bool(wri_arr[r]) and np.isfinite(phys_arr[r]) for r in idxs_sorted
        )
        # Anchor Pass-2 comparison against ALL Stage-A scored candidates (DB + Stage-A edits/writers!)
        # so a Pass-2 decoy cannot falsely beat DB when Stage-A already has a stronger edit or writer!
        sa_phys_vals = [float(phys_arr[r]) for r in idxs_sorted if np.isfinite(phys_arr[r])] if phys_scores is not None else []
        has_sa_phys = bool(sa_phys_vals)
        sa_max_p = max(sa_phys_vals) if sa_phys_vals else m_max_p

        # --- Step 1: C1BagGraphMatcher v4 auditable promotion ---
        cur_list: list[tuple[str, str, str, int, int]] = list(base_top)  # (mk, smi, src, base_rk, row_idx)
        entering_log: list[dict[str, Any]] = []
        c1_promoted_here: list[tuple[str, int, float]] = []  # (mk, tier, prob)
        c1_max_q = 0.0
        if policy.c1_enabled and c1_map and idxs_sorted:
            # Find eligible DB member metric_keys on this query
            c1_cands: list[tuple[int, float, int, str, int]] = []  # (tier, prob, nm, mk, row_idx)
            seen_c1_mk: set[str] = set()
            for r in idxs_sorted:
                if not (bool(mem_arr[r]) and not bool(wri_arr[r])):
                    continue
                smi = sm_arr[r]
                mk = km.get(smi, "")
                if not mk or mk in seen_c1_mk:
                    continue
                hit = c1_map.get((qi, mk)) or c1_map.get((qi, ik_arr[r]))
                if hit is None:
                    continue
                pv, nmv = hit
                if nmv < int(policy.c1_min_peaks):
                    continue
                c1_max_q = max(c1_max_q, pv)
                # Physics non-contradiction z-score relative to query DB members
                pz = (float(phys_arr[r]) - m_mean_p) / m_sd_p if (has_db_phys and np.isfinite(phys_arr[r])) else 0.0
                if pv >= float(policy.c1_rank1_thresh) and pz >= float(policy.c1_rank1_min_phys_z):
                    seen_c1_mk.add(mk)
                    c1_cands.append((1, pv, nmv, mk, r))
                elif (
                    float(policy.c1_slot2_thresh) < float(policy.c1_rank1_thresh)
                    and pv >= float(policy.c1_slot2_thresh)
                    and pz >= float(policy.c1_slot2_min_phys_z)
                ):
                    seen_c1_mk.add(mk)
                    c1_cands.append((2, pv, nmv, mk, r))

            # Sort: Tier-1 first, then prob DESC, then base rank ASC
            c1_cands.sort(key=lambda t: (t[0], -t[1], -t[2], t[3]))
            c1_cands = c1_cands[: max(0, int(policy.c1_max_promote_per_query))]

            next_t1_pos = 0
            next_t2_pos = int(policy.c1_slot2_rank) - 1
            c1_t1_locked = 0
            c1_t2_locked = 0
            c1_promoted_mks: set[str] = set()
            for tier, pv, _nmv, mk, r in c1_cands:
                # Find current position if already in cur_list
                cur_pos = next((idx_p for idx_p, item in enumerate(cur_list) if item[0] == mk), None)
                if tier == 1:
                    target_pos = next_t1_pos
                else:
                    next_t2_pos = max(next_t2_pos, next_t1_pos)
                    target_pos = next_t2_pos

                # Protect existing Rank-1 Stage-A writer BEFORE C1 insertion unless C1 proves
                # explicit actual-displaced-key margin >= p2_old_writer_override_margin on SHARED finite engines!
                c1_phys_val = float(phys_arr[r]) if np.isfinite(phys_arr[r]) else None
                c1_eng_z = _slot_engine_z(r)
                if (
                    target_pos == 0
                    and cur_list
                    and cur_list[0][2] == SRC_WRI
                    and cur_list[0][0] != mk
                    and policy.p2_protect_stagea_top1_writer
                ):
                    wri_r1_row = cur_list[0][4]
                    wri_r1_phys = (
                        float(phys_arr[wri_r1_row])
                        if (wri_r1_row is not None and np.isfinite(phys_arr[wri_r1_row]))
                        else None
                    )
                    c1_vs_wri_r1 = _comparative_physics_margin(c1_phys_val, c1_eng_z, wri_r1_row, wri_r1_phys)
                    can_override_r1_wri = (
                        c1_vs_wri_r1 is not None
                        and c1_vs_wri_r1 >= float(policy.p2_old_writer_override_margin)
                    )
                    if not can_override_r1_wri:
                        target_pos = 1
                        next_t1_pos = max(next_t1_pos, 1)

                if cur_pos is not None and cur_pos <= target_pos:
                    # Already at or better than target slot — no displacement needed, but still locked!
                    c1_promoted_mks.add(mk)
                    if tier == 1:
                        next_t1_pos = max(next_t1_pos + 1, cur_pos + 1)
                        c1_t1_locked = max(c1_t1_locked, cur_pos + 1)
                    else:
                        next_t2_pos = max(next_t2_pos + 1, cur_pos + 1)
                        c1_t2_locked += 1
                    continue

                ins_at = min(target_pos, len(cur_list))
                evict_idx_for_wri: int | None = None
                if cur_pos is None and len(cur_list) >= k_top and policy.p2_protect_stagea_writers_in_top25:
                    # Inserting from outside Top-25 would evict cur_list[k_top - 1]. If that slot is a
                    # protected Stage-A writer, evict the lowest-ranked non-writer non-C1 slot instead
                    # (preserving incumbent relative order); if none exists, require explicit override margin!
                    tail_item = cur_list[k_top - 1]
                    if tail_item[2] == SRC_WRI:
                        evict_idx_for_wri = next(
                            (
                                idx_e
                                for idx_e in range(k_top - 2, -1, -1)
                                if cur_list[idx_e][2] != SRC_WRI and cur_list[idx_e][0] not in c1_promoted_mks
                            ),
                            None,
                        )
                        if evict_idx_for_wri is None:
                            tail_row = tail_item[4]
                            tail_phys = (
                                float(phys_arr[tail_row])
                                if (tail_row is not None and np.isfinite(phys_arr[tail_row]))
                                else None
                            )
                            c1_vs_tail = _comparative_physics_margin(c1_phys_val, c1_eng_z, tail_row, tail_phys)
                            can_evict_tail_wri = (
                                c1_vs_tail is not None
                                and c1_vs_tail >= float(policy.p2_old_writer_override_margin)
                            )
                            if not can_evict_tail_wri:
                                continue

                if cur_pos is not None:
                    item = cur_list.pop(cur_pos)
                else:
                    if evict_idx_for_wri is not None:
                        cur_list.pop(evict_idx_for_wri)
                        if evict_idx_for_wri < ins_at:
                            ins_at = max(0, ins_at - 1)
                    item = (mk, sm_arr[r], SRC_MEM, 0, r)
                    n_c1_from_out += 1
                ins_at = min(ins_at, len(cur_list))
                prev_slot_mk = cur_list[ins_at][0] if ins_at < len(cur_list) else ""
                prev_slot_src = cur_list[ins_at][2] if ins_at < len(cur_list) else "none"
                prev_slot_row = cur_list[ins_at][4] if ins_at < len(cur_list) else None
                prev_slot_phys = (
                    float(phys_arr[prev_slot_row])
                    if (prev_slot_row is not None and np.isfinite(phys_arr[prev_slot_row]))
                    else None
                )
                c1_vs_prev = _comparative_physics_margin(c1_phys_val, c1_eng_z, prev_slot_row, prev_slot_phys)
                c1_margin_disp = round(float(c1_vs_prev), 3) if c1_vs_prev is not None else None
                cur_list.insert(ins_at, item)
                if len(cur_list) > k_top:
                    cur_list = cur_list[:k_top]
                c1_promoted_mks.add(mk)
                c1_promoted_here.append((mk, tier, pv))
                entering_log.append(
                    {
                        "entering_key": mk,
                        "entering_origin": f"c1_v4_t{tier}",
                        "displaced_key": prev_slot_mk,
                        "displaced_origin": prev_slot_src,
                        "rank": ins_at + 1,
                        "evidence": round(pv, 4),
                        "margin_vs_displaced": c1_margin_disp,
                    }
                )
                if ins_at == 0:
                    c1_r1_disp_origin[prev_slot_src] = c1_r1_disp_origin.get(prev_slot_src, 0) + 1
                if tier == 1:
                    next_t1_pos = max(next_t1_pos, ins_at) + 1
                    c1_t1_locked = max(c1_t1_locked, ins_at + 1)
                    n_c1_r1 += 1
                else:
                    next_t2_pos = max(next_t2_pos, ins_at) + 1
                    c1_t2_locked += 1
                    n_c1_s2 += 1
            if c1_promoted_here:
                n_c1_q += 1
        else:
            c1_t1_locked = 0
            c1_t2_locked = 0

        # --- Step 2: Calibrated Pass-2 C3 + GraphCompletionDecoder v2 entry ---
        p2_entered_here = False
        final_entries: list[tuple[str, str, str, int | None, dict[str, Any] | None]] = [
            (mk, smi, src, r_idx, None) for mk, smi, src, _brk, r_idx in cur_list
        ]

        q_p2_raw = p2_by_q.get(qi, [])
        c1_locked = max(c1_max_q, float(qf["c1_m1_prob"])) >= float(policy.c1_exclude_pass2_prob)
        if policy.pass2_enabled and q_p2_raw and not c1_locked:
            # Resolve metric_key for ALL DB rows of this query (including #61+) so no DB duplicate leaks in!
            missing_db_sm = [
                sm_arr[r]
                for r in idxs_sorted
                if bool(mem_arr[r]) and not bool(wri_arr[r]) and sm_arr[r] and sm_arr[r] not in km
            ]
            if missing_db_sm:
                km = resolve_metric_keys(sorted(set(missing_db_sm)), km, workers=workers)
            db_mks = {
                km.get(sm_arr[r], "")
                for r in idxs_sorted
                if bool(mem_arr[r]) and not bool(wri_arr[r]) and sm_arr[r]
            }
            # Deduplicate Pass-2 by metric_key (keeping highest rank_score; preserving gc_v2 tag if best)
            dedup_p2: dict[str, dict[str, Any]] = {}
            for cand in q_p2_raw:
                mk = cand["metric_key"]
                if mk in db_mks or mk in {x[0] for x in cur_list}:
                    continue
                prev = dedup_p2.get(mk)
                if prev is None or (cand["rank_score"], cand["source"] == SRC_GC_V2) > (
                    prev["rank_score"],
                    prev["source"] == SRC_GC_V2,
                ):
                    dedup_p2[mk] = cand

            p2_sorted = sorted(dedup_p2.values(), key=lambda c: (-float(c["rank_score"]), str(c["ik14"])))
            if p2_sorted:
                m_cnt_q = int(round(float(qf["m_cnt"])))
                h1 = p2_sorted[0]
                h1_phys_val = float(h1["p2_phys"])
                has_h1_phys = math.isfinite(h1_phys_val)
                h2_phys = float(p2_sorted[1]["p2_phys"]) if len(p2_sorted) >= 2 else (h1_phys_val - 1.0)
                # `p2_phys` is ALREADY in bag-size-invariant Stage-A sigma units — compare against ALL Stage-A!
                # NEVER fabricate a positive +2.0 margin when incumbent physics is missing: default to 0.0 (no advantage).
                h1_vs_mmax = (
                    float(np.clip(h1_phys_val - sa_max_p, -4.0, 4.0))
                    if (has_sa_phys and has_h1_phys)
                    else 0.0
                )
                h1_margin = float(np.clip(h1_phys_val - h2_phys, 0.0, 4.0)) if has_h1_phys else 0.0

                feat_q = {
                    **qf,
                    "h1_vs_mmax_phys": h1_vs_mmax,
                    "h1_margin_phys": h1_margin,
                    "h1_fh_gap": float(np.clip(float(h1["fh_gap"]), -4.0, 4.0)),
                }
                p_disp = (1.0 - 1e-6) if m_cnt_q == 0 else _compute_p2_disp_prob(feat_q, policy)

                # Compare incoming `h1` directly against the ACTUAL incumbent Rank-1 key (DB, edit, OR old writer!).
                # Compute comparative physics margin STRICTLY over the shared finite engine subset present on BOTH
                # rows (requiring >= 1 shared finite engine; 0 shared finite engines fails closed -> keep incumbent!).
                inc_r1_src = cur_list[0][2] if cur_list else "none"
                inc_r1_row = cur_list[0][4] if cur_list else None
                inc_r1_phys = (
                    float(phys_arr[inc_r1_row])
                    if (inc_r1_row is not None and np.isfinite(phys_arr[inc_r1_row]))
                    else None
                )
                raw_h1_vs_inc_r1 = _comparative_physics_margin(
                    h1_phys_val if has_h1_phys else None,
                    h1.get("engine_z"),
                    inc_r1_row,
                    inc_r1_phys,
                )
                h1_vs_inc_r1 = (
                    float(np.clip(raw_h1_vs_inc_r1, -4.0, 4.0))
                    if raw_h1_vs_inc_r1 is not None
                    else None
                )

                # Determine whether Pass-2 can displace Rank-1 (fail-closed when incumbent physics is missing!)
                c1_protected_prefix = c1_t1_locked
                if not cur_list:
                    can_take_r1 = has_h1_phys
                elif not has_h1_phys or inc_r1_phys is None or h1_vs_inc_r1 is None:
                    # Present incumbent has missing/non-finite physics -> NEVER authorize a Rank-1 takeover!
                    can_take_r1 = False
                elif m_cnt_q == 0:
                    if policy.p2_protect_stagea_top1_writer and inc_r1_src == SRC_WRI:
                        can_take_r1 = (
                            c1_protected_prefix == 0
                            and h1_vs_inc_r1 >= float(policy.p2_old_writer_override_margin)
                        )
                    else:
                        can_take_r1 = (
                            c1_protected_prefix == 0
                            and h1_vs_inc_r1 >= float(policy.p2_rank1_min_margin)
                        )
                else:
                    if inc_r1_src == SRC_WRI and policy.p2_protect_stagea_top1_writer:
                        can_beat_inc_r1 = h1_vs_inc_r1 >= float(policy.p2_old_writer_override_margin)
                    else:
                        can_beat_inc_r1 = h1_vs_inc_r1 >= float(policy.p2_rank1_min_margin)
                    can_take_r1 = (
                        c1_protected_prefix == 0
                        and has_sa_phys
                        and p_disp >= float(policy.p2_rank1_thresh)
                        and h1_vs_mmax >= float(policy.p2_rank1_min_margin)
                        and can_beat_inc_r1
                    )

                merged: list[tuple[str, str, str, int | float, bool]] | None = None
                chosen_p2: list[dict[str, Any]] = []

                if str(policy.p2_merge_mode).lower() == "bayes":
                    # Calibrated Bayes-Posterior Slot Merge (strictly outside Arm2; preserves Stage-A internal order 100%!)
                    eligible = (m_cnt_q == 0) or (
                        p_disp >= float(policy.p2_insert_thresh)
                        and h1_vs_mmax >= float(policy.p2_min_h1_vs_mmax)
                    )
                    if eligible:
                        cap_p2 = int(policy.p2_max_slots_empty_db) if m_cnt_q == 0 else int(policy.p2_max_slots_db_present)
                        # Filter out deeply inferior Pass-2 tail decoys on DB-present queries
                        if m_cnt_q > 0 and has_sa_phys:
                            p2_pool = [
                                c
                                for c in p2_sorted
                                if (float(c["p2_phys"]) - sa_max_p) >= float(policy.p2_cand_min_vs_mmax)
                            ]
                        else:
                            p2_pool = list(p2_sorted)
                        if p2_pool:
                            # Normalize softmax over top-12 Pass-2 candidates so adding GC v3 never dilutes q_h[0]!
                            k_soft = min(25, len(p2_pool))
                            k_norm = min(12, k_soft)
                            u_p2 = np.array([float(c["rank_score"]) for c in p2_pool[:k_soft]], dtype=np.float64)
                            tau_h = max(float(policy.p2_tau_h), 0.05)
                            z_p2 = (u_p2 - float(u_p2.max())) / tau_h
                            exp_p2 = np.exp(np.clip(z_p2, -40.0, 0.0))
                            prob_p2 = exp_p2 / max(float(exp_p2[:k_norm].sum()), 1e-12)
                            mass_p2 = float(p_disp) * float(policy.p2_p_in_h) * prob_p2

                            # Exact Arm2 Stage-A posterior over Top-25 (base_scores are log P_arm2!)
                            if cur_list:
                                b_sc = np.array(
                                    [
                                        float(base_arr[r_idx]) if (r_idx is not None and np.isfinite(base_arr[r_idx])) else -25.0
                                        for _mk, _sm, _sr, _brk, r_idx in cur_list
                                    ],
                                    dtype=np.float64,
                                )
                                z_b = b_sc - float(b_sc.max())
                                prob_b = np.exp(np.clip(z_b, -40.0, 0.0))
                                prob_b /= max(float(prob_b.sum()), 1e-12)
                                mass_b = (1.0 - float(p_disp)) * prob_b
                                # Lock C1-promoted prefix above Pass-2 cleanly
                                for ci in range(min(c1_protected_prefix, len(mass_b))):
                                    mass_b[ci] = 10.0 - 0.01 * ci
                                if c1_t2_locked > 0 and c1_protected_prefix < len(mass_b):
                                    mass_b[c1_protected_prefix] = max(float(mass_b[c1_protected_prefix]), 5.0)
                            else:
                                mass_b = np.zeros(0, dtype=np.float64)

                            cand_cap = min(cap_p2, k_soft)
                            chosen_p2 = list(p2_pool[:cand_cap])
                            chosen_masses = [float(mass_p2[j]) for j in range(cand_cap)]

                            # Optional GC v2/v3 diversity slot reservation when competitive
                            if (
                                cand_cap >= int(policy.gc_v2_reserve_min_alloc)
                                and policy.gc_v2_reserve_slot
                                and not any(c["source"] == SRC_GC_V2 for c in chosen_p2)
                            ):
                                best_gc_idx = next(
                                    (j for j in range(cand_cap, k_soft) if p2_pool[j]["source"] == SRC_GC_V2),
                                    None,
                                )
                                if best_gc_idx is not None:
                                    best_gc = p2_pool[best_gc_idx]
                                    gc_gap = float(best_gc["p2_phys"]) - float(h1["p2_phys"])
                                    if gc_gap >= float(policy.gc_v2_reserve_min_phys_gap):
                                        chosen_p2[-1] = best_gc
                                        chosen_masses[-1] = float(mass_p2[best_gc_idx])

                            # 3-tier prefix protection strictly outside Arm2:
                            #   Tier 1 (can_take_r1): Rank-1 eligible (proven +margin over ALL Stage-A & actual Rank-1!)
                            #   Tier 2 (p_disp >= top3_thresh & h1_vs_mmax >= top3_min_margin): Rank-1 locked; competes Ranks 2..25
                            #   Tier 3 (tail insurance): Top-`p2_min_start_rank_mid` Stage-A slots strictly locked; enters Ranks 6..25
                            if can_take_r1:
                                locked_prefix = min(c1_protected_prefix, len(cur_list))
                            elif (
                                m_cnt_q == 0
                                or (
                                    p_disp >= float(policy.p2_top3_thresh)
                                    and h1_vs_mmax >= float(policy.p2_top3_min_margin)
                                )
                            ):
                                locked_prefix = min(max(c1_protected_prefix, 1), len(cur_list))
                            else:
                                locked_prefix = min(max(c1_protected_prefix, int(policy.p2_min_start_rank_mid)), len(cur_list))

                            # Lock protected Stage-A prefix strictly untouched; reserve Stage-A Top-25 writer
                            # membership BEFORE Bayes slot merging, then merge surviving incumbents (in STRICT
                            # original cur_list order!) with surviving Pass-2 candidates by Bayes mass!
                            prefix_raw: list[tuple[str, str, str, int | float, bool]] = [
                                (mk, smi, src, brk, False)
                                for mk, smi, src, brk, _r in cur_list[:locked_prefix]
                            ]
                            rem_k = max(0, k_top - len(prefix_raw))
                            eff_p2_masses = [float(chosen_masses[pj]) for pj in range(len(chosen_p2))]
                            # When Tier-1 `can_take_r1` explicitly cleared all safety & margin gates,
                            # allow `h1` (pj == 0) to take Rank 1 cleanly over `cur_list[0]`!
                            if eff_p2_masses and can_take_r1 and locked_prefix == 0 and len(mass_b) > 0:
                                eff_p2_masses[0] = max(eff_p2_masses[0], float(mass_b[0]) + 1e-6)

                            rem_base_bis = list(range(locked_prefix, len(cur_list)))
                            if policy.p2_protect_stagea_writers_in_top25:
                                reserved_wri_bis = [bi for bi in rem_base_bis if cur_list[bi][2] == SRC_WRI]
                                free_base_bis = [bi for bi in rem_base_bis if cur_list[bi][2] != SRC_WRI]
                            else:
                                reserved_wri_bis = []
                                free_base_bis = rem_base_bis

                            if len(reserved_wri_bis) >= rem_k:
                                kept_base_bis = sorted(reserved_wri_bis[:rem_k])
                                kept_p2_pjs: list[int] = []
                            else:
                                free_slots = rem_k - len(reserved_wri_bis)
                                pool_rem: list[tuple[float, int, int, bool]] = [
                                    (-float(mass_b[bi]), 0, bi, False) for bi in free_base_bis
                                ]
                                for pj, m_val in enumerate(eff_p2_masses):
                                    pool_rem.append((-m_val, 1, pj, True))
                                pool_rem.sort(key=lambda t: (t[0], t[1], t[2]))
                                winners = pool_rem[:free_slots]
                                kept_base_bis = sorted(
                                    set(reserved_wri_bis) | {t[2] for t in winners if not t[3]}
                                )
                                kept_p2_pjs = sorted(t[2] for t in winners if t[3])

                            # Strict order-preserving two-pointer merge of surviving incumbents and Pass-2!
                            merged_rem: list[tuple[str, str, str, int | float, bool]] = []
                            bi_pos = 0
                            pj_pos = 0
                            while bi_pos < len(kept_base_bis) or pj_pos < len(kept_p2_pjs):
                                if pj_pos >= len(kept_p2_pjs):
                                    bi = kept_base_bis[bi_pos]
                                    bi_pos += 1
                                    mk, smi, src, brk, _r = cur_list[bi]
                                    merged_rem.append((mk, smi, src, brk, False))
                                elif bi_pos >= len(kept_base_bis):
                                    pj = kept_p2_pjs[pj_pos]
                                    pj_pos += 1
                                    c_obj = chosen_p2[pj]
                                    merged_rem.append(
                                        (c_obj["metric_key"], c_obj["smiles"], c_obj["source"], float(c_obj["rank_score"]), True)
                                    )
                                else:
                                    bi = kept_base_bis[bi_pos]
                                    pj = kept_p2_pjs[pj_pos]
                                    if float(eff_p2_masses[pj]) > float(mass_b[bi]):
                                        pj_pos += 1
                                        c_obj = chosen_p2[pj]
                                        merged_rem.append(
                                            (c_obj["metric_key"], c_obj["smiles"], c_obj["source"], float(c_obj["rank_score"]), True)
                                        )
                                    else:
                                        bi_pos += 1
                                        mk, smi, src, brk, _r = cur_list[bi]
                                        merged_rem.append((mk, smi, src, brk, False))

                            merged_raw = prefix_raw + merged_rem[:rem_k]
                            if any(it[4] for it in merged_raw):
                                merged = merged_raw
                else:
                    # Legacy interleave mode
                    k_alloc = 0
                    start_rank = k_top + 1
                    two_to_one = False
                    if m_cnt_q == 0:
                        k_alloc = min(len(p2_sorted), int(policy.p2_max_slots_empty_db))
                        start_rank = 1 if can_take_r1 else 2
                        two_to_one = True
                    elif p_disp >= float(policy.p2_insert_thresh):
                        if p_disp >= float(policy.p2_rank1_thresh) and h1_vs_mmax >= float(policy.p2_rank1_min_margin):
                            start_rank = max(1, c1_protected_prefix + 1) if can_take_r1 else max(2, c1_protected_prefix + 1)
                            two_to_one = p_disp >= float(policy.p2_high_conf_2to1_thresh)
                        elif p_disp >= float(policy.p2_top3_thresh) and h1_vs_mmax >= float(policy.p2_top3_min_margin):
                            start_rank = max(2, c1_protected_prefix + 1 + (1 if c1_t2_locked > 0 else 0))
                        elif h1_vs_mmax >= -0.5:
                            start_rank = max(int(policy.p2_min_start_rank_mid), c1_protected_prefix + 1)
                        else:
                            start_rank = max(int(policy.p2_min_start_rank_tail), c1_protected_prefix + 1)

                        raw_alloc = int(round(p_disp * float(policy.p2_max_slots_db_present) / 0.70))
                        k_alloc = max(1, min(int(policy.p2_max_slots_db_present), raw_alloc, len(p2_sorted), max(0, k_top - start_rank + 1)))

                    if k_alloc > 0 and start_rank <= k_top:
                        prefix_n = max(0, min(len(cur_list), int(start_rank) - 1))
                        n_base_rem = max(0, len(cur_list) - prefix_n)
                        max_p2_fit = _max_pass2_interleave_capacity(
                            k_top - prefix_n, n_base_rem, two_to_one=two_to_one
                        )
                        k_eff = min(k_alloc, max_p2_fit, len(p2_sorted))
                        chosen_p2 = list(p2_sorted[:k_eff])
                        if (
                            k_eff > 0
                            and policy.gc_v2_reserve_slot
                            and k_eff >= int(policy.gc_v2_reserve_min_alloc)
                            and not any(c["source"] == SRC_GC_V2 for c in chosen_p2)
                        ):
                            best_gc = next((c for c in p2_sorted[k_eff:] if c["source"] == SRC_GC_V2), None)
                            if best_gc is not None:
                                gc_gap = float(best_gc["p2_phys"]) - float(h1["p2_phys"])
                                if gc_gap >= float(policy.gc_v2_reserve_min_phys_gap):
                                    chosen_p2[-1] = best_gc

                        base_for_merge = [(mk, smi, src, brk) for mk, smi, src, brk, _r in cur_list]
                        p2_for_merge = [(c["metric_key"], c["smiles"], c["source"], float(c["rank_score"])) for c in chosen_p2]
                        merged = _interleave_pass2_with_base(
                            base_for_merge,
                            p2_for_merge,
                            k=k_top,
                            start_rank=start_rank,
                            k_alloc=len(chosen_p2),
                            two_to_one=two_to_one,
                            protect_stagea_writers=bool(policy.p2_protect_stagea_writers_in_top25),
                        )

                if merged is not None:
                    p2_by_mk = {c["metric_key"]: c for c in chosen_p2}
                    cur_by_mk = {mk: r_idx for mk, _smi, _src, _brk, r_idx in cur_list}
                    final_entries = []
                    for pos_i, (mk, smi, src, _meta, is_p2) in enumerate(merged, start=1):
                        if is_p2:
                            cand_obj = p2_by_mk[mk]
                            final_entries.append((mk, smi, src, None, cand_obj))
                            slot_idx0 = pos_i - 1
                            disp_slot_mk = cur_list[slot_idx0][0] if slot_idx0 < len(cur_list) else ""
                            disp_slot_src = cur_list[slot_idx0][2] if slot_idx0 < len(cur_list) else "none"
                            disp_slot_row = cur_list[slot_idx0][4] if slot_idx0 < len(cur_list) else None
                            disp_slot_phys = (
                                float(phys_arr[disp_slot_row])
                                if (disp_slot_row is not None and np.isfinite(phys_arr[disp_slot_row]))
                                else None
                            )
                            raw_margin_vs_disp = _comparative_physics_margin(
                                float(cand_obj["p2_phys"]),
                                cand_obj.get("engine_z"),
                                disp_slot_row,
                                disp_slot_phys,
                            )
                            margin_vs_disp = (
                                round(float(raw_margin_vs_disp), 3)
                                if raw_margin_vs_disp is not None
                                else None
                            )
                            entering_log.append(
                                {
                                    "entering_key": mk,
                                    "entering_origin": src,
                                    "displaced_key": disp_slot_mk,
                                    "displaced_origin": disp_slot_src,
                                    "rank": pos_i,
                                    "evidence": round(float(p_disp), 4),
                                    "margin_vs_displaced": margin_vs_disp,
                                    "h1_vs_mmax_phys": round(float(h1_vs_mmax), 3),
                                }
                            )
                            if src == SRC_GC_V2:
                                n_p2_gc_entered += 1
                            else:
                                n_p2_c3_entered += 1
                            if pos_i == 1:
                                n_p2_r1 += 1
                                p2_r1_disp_origin[inc_r1_src] = p2_r1_disp_origin.get(inc_r1_src, 0) + 1
                            p2_entered_here = True
                        else:
                            final_entries.append((mk, smi, src, cur_by_mk[mk], None))
                    if p2_entered_here:
                        n_p2_q += 1

        # --- Step 3: Materialize exact scores if any displacement occurred on this query ---
        changed = bool(c1_promoted_here or p2_entered_here)
        if changed:
            # Demote all existing rows of this query safely below 0.0 (preserving relative order),
            # then assign strictly decreasing finite scores [100.0 - rank] to the canonical winner rows!
            if idxs:
                seg_sc = out_scores_base[idxs]
                fin_m = np.isfinite(seg_sc)
                if fin_m.any():
                    mx_s = float(np.max(seg_sc[fin_m]))
                    mn_s = float(np.min(seg_sc[fin_m]))
                    span = max(mx_s - mn_s, 1.0)
                    # Preserve nonfinite values explicitly so upstream NaN/inf bugs are never silently masked!
                    demoted = np.where(fin_m, -10.0 - (mx_s - seg_sc) / span * 50.0, seg_sc)
                else:
                    demoted = seg_sc.copy()
                out_scores_base[idxs] = demoted

            for rank_1, (_mk, _smi, _src, r_idx, cand_obj) in enumerate(final_entries, start=1):
                new_sc = 100.0 - float(rank_1)
                if r_idx is not None:
                    out_scores_base[r_idx] = new_sc
                else:
                    assert cand_obj is not None
                    appended_rows.append(cand_obj)
                    appended_scores.append(new_sc)

        # --- Step 4: Auditable per-query displacement telemetry ---
        final_mks = {x[0] for x in final_entries}
        displaced_log = [
            {"displaced_key": mk, "displaced_origin": src, "base_rank": brk}
            for mk, _smi, src, brk, _r in base_top
            if mk not in final_mks
        ]
        for d_item in displaced_log:
            d_orig = d_item["displaced_origin"]
            if d_orig in top25_disp_origin:
                top25_disp_origin[d_orig] += 1
        for _mk, _smi, src, _r, _co in final_entries:
            if src == SRC_MEM:
                tot_mem25 += 1
            elif src == SRC_EDIT:
                tot_edit25 += 1
            elif src == SRC_WRI:
                tot_wri25 += 1
            elif src == SRC_PASS2_C3:
                tot_p2c3_25 += 1
            elif src == SRC_GC_V2:
                tot_gcv2_25 += 1
        disp_processed_qids.append(qi)
        final_top1_src = final_entries[0][2] if final_entries else "none"
        final_top1_mk = final_entries[0][0] if final_entries else ""
        if final_entries:
            r1_counts[final_top1_src] = r1_counts.get(final_top1_src, 0) + 1
            if any(mk == final_top1_mk and tier == 1 for mk, tier, _ in c1_promoted_here):
                r1_counts["c1_promoted"] += 1
        else:
            n_processed_empty_q += 1
            disp_empty_qids.append(qi)

        wri_r1_kept = True
        if base_top1_src == SRC_WRI:
            n_base_wri_r1 += 1
            wri_r1_kept = final_top1_mk == base_top1_mk
            if wri_r1_kept:
                n_kept_wri_r1 += 1
        wri25_frac = len(base_wri_mks & final_mks) / len(base_wri_mks) if base_wri_mks else 1.0
        if base_wri_mks:
            wri25_ret_fracs.append(wri25_frac)

        if include_per_query_audit and (changed or displaced_log):
            per_q_audit.append(
                {
                    "qid": qi,
                    "base_top1_source": base_top1_src,
                    "final_top1_source": final_top1_src,
                    "old_writer_top1_kept": bool(wri_r1_kept),
                    "old_writer_top25_frac": round(float(wri25_frac), 4),
                    "entering_keys": entering_log,
                    "displaced_keys": displaced_log,
                }
            )

    # Append newly entering Pass-2 rows matching slots schema
    if appended_rows:
        n_add = len(appended_rows)
        if slots.is_empty():
            add_df = pl.DataFrame(
                {
                    "qid": pl.Series([int(r["qid"]) for r in appended_rows], dtype=pl.Int64),
                    "ik14": pl.Series([str(r["ik14"]) for r in appended_rows], dtype=pl.String),
                    "smiles": pl.Series([str(r["smiles"]) for r in appended_rows], dtype=pl.String),
                    "formula": pl.Series([str(r["formula"]) for r in appended_rows], dtype=pl.String),
                    "member": pl.Series([False] * n_add, dtype=pl.Boolean),
                    "written": pl.Series([True] * n_add, dtype=pl.Boolean),
                    "pass2_source": pl.Series([str(r["source"]) for r in appended_rows], dtype=pl.String),
                }
            )
            out_slots = add_df
            out_scores = np.asarray(appended_scores, dtype=np.float64)
        else:
            row_dict: dict[str, pl.Series] = {}
            for col, dt in slots.schema.items():
                if col == "qid":
                    row_dict[col] = pl.Series(col, [int(r["qid"]) for r in appended_rows], dtype=dt)
                elif col == "ik14":
                    row_dict[col] = pl.Series(col, [str(r["ik14"]) for r in appended_rows], dtype=dt)
                elif col == "smiles":
                    row_dict[col] = pl.Series(col, [str(r["smiles"]) for r in appended_rows], dtype=dt)
                elif col == "formula":
                    row_dict[col] = pl.Series(col, [str(r["formula"]) for r in appended_rows], dtype=dt)
                elif col == "metric_key":
                    row_dict[col] = pl.Series(col, [str(r["metric_key"]) for r in appended_rows], dtype=dt)
                elif col == "member":
                    row_dict[col] = pl.Series(col, [False] * n_add, dtype=pl.Boolean)
                elif col in ("written", "hyp", "generated", "pass2_written"):
                    row_dict[col] = pl.Series(col, [True] * n_add, dtype=pl.Boolean)
                elif col == "pass2_source":
                    row_dict[col] = pl.Series(col, [str(r["source"]) for r in appended_rows], dtype=pl.String)
                else:
                    row_dict[col] = pl.Series(col, [None] * n_add, dtype=dt)
            add_df = pl.DataFrame(row_dict)
            out_slots = pl.concat([slots, add_df], how="vertical_relaxed")
            out_scores = np.concatenate([out_scores_base, np.asarray(appended_scores, dtype=np.float64)])
    else:
        out_slots = slots
        out_scores = out_scores_base

    denom_q = max(1, n_q)
    audit: dict[str, Any] = {
        "policy_enabled": bool(policy.enabled),
        "n_queries": n_q,
        "processed_empty_queries": n_processed_empty_q,
        "upstream_processed_qids": sorted(disp_processed_qids),
        "upstream_empty_qids": sorted(disp_empty_qids),
        "pi_p50": round(float(base_diag["pi_p50"]), 5) if (base_diag and "pi_p50" in base_diag) else None,
        "w_c2_mean": round(float(base_diag["w_c2_mean"]), 5) if (base_diag and "w_c2_mean" in base_diag) else None,
        "mean_at_25": {
            "mem": round(tot_mem25 / denom_q, 3),
            "hyp_stagea": round((tot_edit25 + tot_wri25) / denom_q, 3),
            "edit_stagea": round(tot_edit25 / denom_q, 3),
            "wri_stagea": round(tot_wri25 / denom_q, 3),
            "pass2_c3": round(tot_p2c3_25 / denom_q, 3),
            "gc_v2": round(tot_gcv2_25 / denom_q, 3),
        },
        "rank1_rates": {
            "mem": round(r1_counts[SRC_MEM] / denom_q, 4),
            "edit_stagea": round(r1_counts[SRC_EDIT] / denom_q, 4),
            "wri_stagea": round(r1_counts[SRC_WRI] / denom_q, 4),
            "pass2_c3": round(r1_counts[SRC_PASS2_C3] / denom_q, 4),
            "gc_v2": round(r1_counts[SRC_GC_V2] / denom_q, 4),
            "wri_total": round((r1_counts[SRC_WRI] + r1_counts[SRC_PASS2_C3] + r1_counts[SRC_GC_V2]) / denom_q, 4),
            "c1_promoted": round(r1_counts["c1_promoted"] / denom_q, 4),
        },
        "old_writer_retention": {
            "n_base_wri_r1": n_base_wri_r1,
            "n_kept_wri_r1": n_kept_wri_r1,
            "top1": round(n_kept_wri_r1 / max(1, n_base_wri_r1), 5) if n_base_wri_r1 > 0 else 1.0,
            "top25": round(float(np.mean(wri25_ret_fracs)), 5) if wri25_ret_fracs else 1.0,
        },
        "c1_displacements": {
            "queries_promoted": n_c1_q,
            "rank1_promoted": n_c1_r1,
            "slot2_promoted": n_c1_s2,
            "entering_from_outside_top25": n_c1_from_out,
            "rank1_displaced_by_origin": c1_r1_disp_origin,
        },
        "pass2_displacements": {
            "queries_entered": n_p2_q,
            "rank1_entered": n_p2_r1,
            "pass2_c3_keys_entered": n_p2_c3_entered,
            "gc_v2_keys_entered": n_p2_gc_entered,
            "invalid_score_rejected": n_p2_invalid_rejected,
            "rows_appended": len(appended_rows),
            "rank1_displaced_by_origin": p2_r1_disp_origin,
        },
        "displaced_top25_by_origin": top25_disp_origin,
    }
    if include_per_query_audit:
        audit["per_query"] = per_q_audit
    return out_slots, out_scores, km, audit
