from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import c1_gate, c3_gate, lb_calibrate

COARSE_LB_WEIGHTS: dict[str, float] = {
    "c1": 0.18,
    "c2": 0.54,
    "c3_np": 0.22,
    "c3_ot": 0.06,
}
C12_COARSE: frozenset[str] = frozenset({"c1", "c2"})
C12_FINE: frozenset[str] = frozenset(lb_calibrate.C12_STRATA)
FINE_ONLY_STRATA: frozenset[str] = frozenset(lb_calibrate.STRATA) - frozenset({"c3_np", "c3_other"})

PARAM_NAMES: tuple[str, ...] = (
    "bias",
    "w_c1_prob",
    "w_delta_iso",
    "w_cat_ll_deficit",
    "w_delta_ll_gen",
    "w_cat_margin",
    "w_cat_prior",
    "w_cat_explained",
    "w_delta_bag",
    "w_delta_an",
    "w_gen_margin",
    "temp_cat",
    "temp_gen",
    "max_pi",
    "w_s2_absent",
)
PARAM_INDEX: dict[str, int] = {name: i for i, name in enumerate(PARAM_NAMES)}
DEFAULT_BOUNDS: tuple[tuple[float, float], ...] = (
    (-8.0, 3.0),
    (2.0, 30.0),
    (0.0, 4.0),
    (0.0, 4.0),
    (0.0, 4.0),
    (0.0, 4.0),
    (0.0, 3.0),
    (0.0, 5.0),
    (0.0, 2.0),
    (0.0, 12.0),
    (0.0, 4.0),
    (0.2, 6.0),
    (0.2, 6.0),
    (0.10, 0.95),
    (0.0, 4.0),
)
DEFAULT_MAX_C12_TAX = 0.002


class _ReplayC1Gate:
    def __init__(self, gate: c1_gate.C1Gate) -> None:
        self._gate = gate
        self.neural_temp = float(gate.neural_temp)
        self.max_lib_prob = float(gate.max_lib_prob)
        self.absent_floor = float(gate.absent_floor)
        self.is_v3 = bool(gate.is_v3)
        self.min_s1 = float(gate.min_s1)
        self.feature_names = tuple(gate.feature_names)

    def predict_prob(self, hit: dict) -> float:
        p_raw = hit.get("prob")
        if p_raw is not None:
            try:
                p = float(p_raw)
            except (TypeError, ValueError):
                return 0.0
            if not math.isfinite(p) or p <= 0.0:
                return 0.0
            return float(min(p, self.max_lib_prob))
        return float(self._gate.predict_prob(hit))


@dataclass(frozen=True)
class C1ReplayConfig:
    gate: _ReplayC1Gate
    mode: str = "bayes_odds"
    eps_cat: float = 0.25
    top_lib_hits: int = 10
    log_odds_weight: float = 1.5
    log_odds_bias: float = 0.0
    log_odds_gap_scale: float = 1.5
    log_odds_cap: float = 12.0


@dataclass(frozen=True)
class OOFQuery:
    molecule_id: str
    truth_key: str
    stratum: str
    cluster: str
    cat_keys: list[str]
    cat_scores: np.ndarray
    cat_iso: np.ndarray
    cat_top1_prior: float
    cat_top1_ll_gen: float | None
    cat_anchor_iso_joint: float | None
    cat_anchor_ll_gen: float | None
    c1_prob: float
    gen_keys: list[str]
    gen_s1: np.ndarray
    gen_cross: np.ndarray
    gen_iso: np.ndarray
    gen_an: np.ndarray
    gen_pms3: np.ndarray | None
    gen_prior: np.ndarray | None
    gen_ll_gen: np.ndarray | None
    gen_writer_logp: np.ndarray | None = None
    gen_writer_count: np.ndarray | None = None
    gen_r_slate: np.ndarray | None = None
    gen_r_bilat: np.ndarray | None = None
    gen_explained: np.ndarray | None = None
    gen_ll_obs: np.ndarray | None = None
    cat_anchor_r_slate: float | None = None
    cat_anchor_r_bilat: float | None = None
    cat_anchor_explained: float | None = None
    cat_anchor_ll_obs: float | None = None
    has_iso: bool = True
    cat_explained: np.ndarray | None = None
    cat_s1: np.ndarray | None = None
    cat_cross: np.ndarray | None = None
    cat_an: np.ndarray | None = None
    c1_hits: list[dict] | None = None
    s2_absent_logit: float | None = None


@dataclass(frozen=True)
class PreparedQuery:
    stratum: str
    cluster: str
    truth_key: str
    cat_only_rr: float
    fixed_rr: float
    active: bool
    cat_keys_ord: list[str]
    cat_s_ord: np.ndarray
    cat_key_set: frozenset[str]
    gen_keys_ord: list[str]
    gen_sc_ord: np.ndarray
    c1_clipped: float
    delta_iso: float
    cat_margin_log: float
    cat_top1_prior_pos: float
    pms3_top1_term: float
    ll_deficit: float
    delta_ll_gen: float
    has_ref_ll: bool
    has_delta_ll: bool
    cat_explained_val: float
    has_explained: bool
    delta_bag: float
    has_delta_bag: bool
    delta_an: float
    has_delta_an: bool
    gen_margin_log: float
    has_gen_margin: bool
    softmax_topk: int
    max_inject: int | None
    max_rank: int
    c2c3_max_rank: int
    min_pi: float
    comp_phys_term: float = 0.0
    phys_vetoed: bool = False
    phys_veto_protect_top_k: int = 0
    c1_hits: list[dict] | None = None
    c1_replay: C1ReplayConfig | None = None
    s2_absent_val: float = 0.0
    has_s2_absent: bool = False


def _opt_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_float(val: object, default: float = 0.0) -> float:
    got = _opt_float(val)
    return default if got is None else got


def _parse_seq(val: object) -> list:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        parsed = json.loads(s)
        return list(parsed) if isinstance(parsed, list) else []
    if isinstance(val, (list, tuple)):
        return list(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, pl.Series):
        return val.to_list()
    return []


def _normalize_stratum(raw: object, use_fine: bool) -> str:
    s = str(raw or "").strip().lower()
    if use_fine:
        if s == "c3_ot":
            return "c3_other"
        return s
    if s in ("c3_other", "c3_ot"):
        return "c3_ot"
    if s.startswith("c1"):
        return "c1"
    if s.startswith("c2"):
        return "c2"
    if s == "c3_np":
        return "c3_np"
    if s.startswith("c3"):
        return "c3_ot"
    return s


def resolve_stratum_weights(
    strata: Sequence[str],
    *,
    c3_weight: float = 0.28,
) -> tuple[dict[str, float], frozenset[str], bool]:
    raw_set = {str(s or "").strip().lower() for s in strata if s is not None and str(s).strip()}
    use_fine = bool(raw_set & FINE_ONLY_STRATA)
    base = dict(lb_calibrate.PROBE_ALIGNED_WEIGHTS) if use_fine else dict(COARSE_LB_WEIGHTS)
    c12_set = C12_FINE if use_fine else C12_COARSE
    c3_keys = [k for k in base if k not in c12_set]
    c12_keys = [k for k in base if k in c12_set]
    base_c3 = sum(base[k] for k in c3_keys)
    base_c12 = sum(base[k] for k in c12_keys)
    w_c3 = float(np.clip(c3_weight, 0.0, 1.0))
    w_c12 = 1.0 - w_c3
    out: dict[str, float] = {}
    for k in c12_keys:
        out[k] = base[k] * (w_c12 / base_c12) if base_c12 > 0.0 else 0.0
    for k in c3_keys:
        out[k] = base[k] * (w_c3 / base_c3) if base_c3 > 0.0 else 0.0
    return out, c12_set, use_fine


def _rr_of_keys(keys: Sequence[str], truth_key: str, max_rank: int = MAX_RANK) -> float:
    if not truth_key:
        return 0.0
    for pos, k in enumerate(keys[:max_rank], 1):
        if k == truth_key:
            return 1.0 / float(pos)
    return 0.0


def align_gen_rank_weights(
    params: c3_gate.BayesianInterleaveParams,
    *,
    w_bag: float = 0.25,
    w_cross: float = 1.0,
    w_iso: float = 1.0,
    w_an: float = 6.0,
) -> c3_gate.BayesianInterleaveParams:
    return replace(
        params,
        w_s1_rank=float(w_bag),
        w_cross_rank=float(w_bag) * float(w_cross),
        w_iso_rank=float(w_iso),
        w_an_rank=float(w_an),
    )


def load_c1_replay_config(
    path: Path | str | None,
    *,
    mode: str = "bayes_odds",
    eps_cat: float = 0.25,
    top_lib_hits: int = 10,
    log_odds_weight: float = 1.5,
    log_odds_bias: float = 0.0,
    log_odds_gap_scale: float = 1.5,
    log_odds_cap: float = 12.0,
) -> C1ReplayConfig | None:
    if path is None:
        return None
    gate = c1_gate.C1Gate.load(Path(path))
    return C1ReplayConfig(
        gate=_ReplayC1Gate(gate),
        mode=str(mode),
        eps_cat=float(eps_cat),
        top_lib_hits=int(top_lib_hits),
        log_odds_weight=float(log_odds_weight),
        log_odds_bias=float(log_odds_bias),
        log_odds_gap_scale=float(log_odds_gap_scale),
        log_odds_cap=float(log_odds_cap),
    )


def _has_active_c1_hits(hits: list[dict] | None, replay: C1ReplayConfig | None) -> bool:
    if replay is None or not hits:
        return False
    return any(replay.gate.predict_prob(h) > 0.0 for h in hits[: replay.top_lib_hits])


def _replay_fuse_c1(
    keys: list[str],
    scores_or_probs: np.ndarray,
    hits: list[dict],
    replay: C1ReplayConfig,
    *,
    from_probs: bool,
    max_rank: int,
) -> list[str]:
    if from_probs:
        nt = max(float(replay.gate.neural_temp), 1e-12)
        sc = np.log(np.maximum(np.asarray(scores_or_probs, dtype=np.float64), 1e-30)) / nt
    else:
        sc = np.asarray(scores_or_probs, dtype=np.float64)
    fused = c1_gate.fuse_bayes(
        keys,
        sc,
        hits,
        replay.gate,
        max_rank=max_rank,
        top_lib_hits=replay.top_lib_hits,
        mode=replay.mode,
        eps_cat=replay.eps_cat,
        log_odds_weight=replay.log_odds_weight,
        log_odds_bias=replay.log_odds_bias,
        log_odds_gap_scale=replay.log_odds_gap_scale,
        log_odds_cap=replay.log_odds_cap,
    )
    return [k for k, _, _ in fused]


def load_oof_queries(
    paths: Sequence[Path | str],
    *,
    gen_cands_path: Path | str | None = None,
) -> list[OOFQuery]:
    frames = [pl.read_parquet(Path(p)) for p in paths]
    if not frames:
        raise ValueError("at least one input parquet is required")
    df = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
    if gen_cands_path is not None:
        gdf = pl.read_parquet(Path(gen_cands_path))
        join_cols = [c for c in gdf.columns if c == "molecule_id" or c not in df.columns]
        df = df.join(gdf.select(join_cols), on="molecule_id", how="left")

    cols = set(df.columns)
    raw_strata = df["stratum"].to_list() if "stratum" in cols else ["c2"] * df.height
    _, _, use_fine = resolve_stratum_weights(raw_strata)

    queries: list[OOFQuery] = []
    for row in df.iter_rows(named=True):
        mid = str(row.get("molecule_id") or "")
        truth_key = str(row.get("truth_key") or "")
        stratum = _normalize_stratum(row.get("stratum"), use_fine)
        cluster_raw = row.get("cluster") if "cluster" in cols else row.get("cluster_id")
        cluster = str(cluster_raw) if (cluster_raw is not None and str(cluster_raw)) else mid

        cat_keys_raw = _parse_seq(row.get("cat_keys"))
        cat_scores_raw = _parse_seq(row.get("cat_scores"))
        cat_iso_raw = _parse_seq(row.get("cat_iso"))
        if not cat_keys_raw and cat_scores_raw and isinstance(cat_scores_raw[0], dict):
            cat_keys = [str(d.get("key") or "") for d in cat_scores_raw]
            cat_scores = np.array([_safe_float(d.get("score"), 0.0) for d in cat_scores_raw], dtype=np.float64)
            cat_iso = np.array([_safe_float(d.get("iso"), 0.0) for d in cat_scores_raw], dtype=np.float64)
            n_cat = len(cat_keys)
        else:
            cat_keys = [str(k or "") for k in cat_keys_raw]
            cat_scores = np.array([_safe_float(v, 0.0) for v in cat_scores_raw], dtype=np.float64)
            n_cat = min(len(cat_keys), len(cat_scores))
            cat_keys = cat_keys[:n_cat]
            cat_scores = cat_scores[:n_cat]
            if len(cat_iso_raw) >= n_cat and n_cat > 0:
                cat_iso = np.array([_safe_float(v, 0.0) for v in cat_iso_raw[:n_cat]], dtype=np.float64)
            else:
                cat_iso = np.zeros(n_cat, dtype=np.float64)

        cat_exp_raw = _parse_seq(row.get("cat_iso_explained")) if "cat_iso_explained" in cols else []
        cat_explained = (
            np.array([_safe_float(v, float("nan")) for v in cat_exp_raw[:n_cat]], dtype=np.float64)
            if (n_cat > 0 and len(cat_exp_raw) >= n_cat)
            else None
        )
        cat_s1_raw = _parse_seq(row.get("cat_s1")) if "cat_s1" in cols else []
        cat_s1 = (
            np.array([_safe_float(v, 0.0) for v in cat_s1_raw[:n_cat]], dtype=np.float64)
            if (n_cat > 0 and len(cat_s1_raw) >= n_cat)
            else None
        )
        cat_cr_raw = _parse_seq(row.get("cat_cross")) if "cat_cross" in cols else []
        cat_cross = (
            np.array([_safe_float(v, 0.0) for v in cat_cr_raw[:n_cat]], dtype=np.float64)
            if (n_cat > 0 and len(cat_cr_raw) >= n_cat)
            else None
        )
        cat_an_raw = _parse_seq(row.get("cat_an")) if "cat_an" in cols else []
        cat_an = (
            np.array([_safe_float(v, 0.0) for v in cat_an_raw[:n_cat]], dtype=np.float64)
            if (n_cat > 0 and len(cat_an_raw) >= n_cat)
            else None
        )

        c1_hits_raw = _parse_seq(row.get("c1_hits_json")) if "c1_hits_json" in cols else []
        c1_hits = [dict(h) for h in c1_hits_raw if isinstance(h, dict) and str(h.get("key") or "")] or None

        cat_top1_prior = _safe_float(row.get("cat_top1_prior"), 0.0)
        cat_top1_ll_gen = _opt_float(row.get("cat_top1_ll_gen"))
        cat_anchor_iso_joint = _opt_float(row.get("cat_anchor_iso_joint"))
        cat_anchor_ll_gen = _opt_float(row.get("cat_anchor_ll_gen"))
        if cat_anchor_ll_gen is None:
            cat_anchor_ll_gen = _opt_float(row.get("cat_anchor_ll_gen_joint"))
        cat_anchor_r_slate = _opt_float(row.get("cat_anchor_r_slate_joint"))
        cat_anchor_r_bilat = _opt_float(row.get("cat_anchor_r_bilat_joint"))
        cat_anchor_explained = _opt_float(row.get("cat_anchor_explained_joint"))
        cat_anchor_ll_obs = _opt_float(row.get("cat_anchor_ll_obs_joint"))
        c1_prob = _safe_float(row.get("c1_prob"), 0.0)
        s2_absent_logit = _opt_float(row.get("s2_absent_logit")) if "s2_absent_logit" in cols else None

        gen_cands_raw = _parse_seq(row.get("gen_cands"))
        g_keys: list[str] = []
        g_s1_l: list[float] = []
        g_cr_l: list[float] = []
        g_iso_l: list[float] = []
        g_an_l: list[float] = []
        g_pm_l: list[float] = []
        g_pr_l: list[float] = []
        g_lg_l: list[float] = []
        g_wlp_l: list[float] = []
        g_wc_l: list[float] = []
        g_rs_l: list[float] = []
        g_rb_l: list[float] = []
        g_ex_l: list[float] = []
        g_lo_l: list[float] = []
        g_iso_ok: list[bool] = []

        if gen_cands_raw and isinstance(gen_cands_raw[0], dict):
            kept_orig_idx: list[int] = []
            for orig_j, gc in enumerate(gen_cands_raw):
                if cat_anchor_iso_joint is None:
                    cat_anchor_iso_joint = _opt_float(gc.get("cat_anchor_iso_joint"))
                if cat_anchor_ll_gen is None:
                    cat_anchor_ll_gen = _opt_float(gc.get("cat_anchor_ll_gen_joint"))
                    if cat_anchor_ll_gen is None:
                        cat_anchor_ll_gen = _opt_float(gc.get("cat_anchor_ll_gen"))
                if cat_anchor_r_slate is None:
                    cat_anchor_r_slate = _opt_float(gc.get("cat_anchor_r_slate_joint"))
                if cat_anchor_r_bilat is None:
                    cat_anchor_r_bilat = _opt_float(gc.get("cat_anchor_r_bilat_joint"))
                if cat_anchor_explained is None:
                    cat_anchor_explained = _opt_float(gc.get("cat_anchor_explained_joint"))
                if cat_anchor_ll_obs is None:
                    cat_anchor_ll_obs = _opt_float(gc.get("cat_anchor_ll_obs_joint"))
                gk = str(gc.get("key") or "")
                if not gk:
                    continue
                isok = bool(gc.get("iso_valid", True))
                kept_orig_idx.append(orig_j)
                g_keys.append(gk)
                g_s1_l.append(_safe_float(gc.get("s1"), 0.0))
                g_cr_l.append(_safe_float(gc.get("cross"), 0.0))
                g_iso_l.append(_safe_float(gc.get("iso"), 0.0) if isok else 0.0)
                g_an_l.append(_safe_float(gc.get("an"), 0.0))
                g_pm_l.append(_safe_float(gc.get("pms3"), 0.0))
                g_pr_l.append(_safe_float(gc.get("prior"), 0.0))
                lg_v = _opt_float(gc.get("ll_gen")) if isok else None
                g_lg_l.append(float("nan") if lg_v is None else lg_v)
                wlp_v = _opt_float(gc.get("writer_logp"))
                g_wlp_l.append(float("nan") if wlp_v is None else wlp_v)
                g_wc_l.append(max(0.0, _safe_float(gc.get("writer_count"), 0.0)))
                rs_v = _opt_float(gc.get("r_slate")) if isok else None
                rb_v = _opt_float(gc.get("r_bilat")) if isok else None
                ex_v = _opt_float(gc.get("explained")) if isok else None
                lo_v = _opt_float(gc.get("ll_obs")) if isok else None
                g_rs_l.append(float("nan") if rs_v is None else rs_v)
                g_rb_l.append(float("nan") if rb_v is None else rb_v)
                g_ex_l.append(float("nan") if ex_v is None else ex_v)
                g_lo_l.append(float("nan") if lo_v is None else lo_v)
                g_iso_ok.append(isok)
            row_gen_ll = _parse_seq(row.get("gen_ll_gen"))
            if row_gen_ll and not any(math.isfinite(v) for v in g_lg_l):
                for j, orig_j in enumerate(kept_orig_idx):
                    if orig_j < len(row_gen_ll) and g_iso_ok[j]:
                        lg_v = _opt_float(row_gen_ll[orig_j])
                        g_lg_l[j] = float("nan") if lg_v is None else lg_v
        else:
            gk_raw = _parse_seq(row.get("gen_keys"))
            if not gk_raw and gen_cands_raw and isinstance(gen_cands_raw[0], str):
                gk_raw = gen_cands_raw
            n_g = len(gk_raw)
            if n_g > 0:
                s1_raw = _parse_seq(row.get("gen_s1"))
                cr_raw = _parse_seq(row.get("gen_cross"))
                iso_raw = _parse_seq(row.get("gen_iso"))
                an_raw = _parse_seq(row.get("gen_an"))
                pm_raw = _parse_seq(row.get("gen_pms3"))
                pr_raw = _parse_seq(row.get("gen_prior"))
                lg_raw = _parse_seq(row.get("gen_ll_gen"))
                wlp_raw = _parse_seq(row.get("gen_writer_logp"))
                wc_raw = _parse_seq(row.get("gen_writer_count"))
                for j in range(n_g):
                    gk = str(gk_raw[j] or "")
                    if not gk:
                        continue
                    g_keys.append(gk)
                    g_s1_l.append(_safe_float(s1_raw[j], 0.0) if j < len(s1_raw) else 0.0)
                    g_cr_l.append(_safe_float(cr_raw[j], 0.0) if j < len(cr_raw) else 0.0)
                    g_iso_l.append(_safe_float(iso_raw[j], 0.0) if j < len(iso_raw) else 0.0)
                    g_an_l.append(_safe_float(an_raw[j], 0.0) if j < len(an_raw) else 0.0)
                    g_pm_l.append(_safe_float(pm_raw[j], 0.0) if j < len(pm_raw) else 0.0)
                    g_pr_l.append(_safe_float(pr_raw[j], 0.0) if j < len(pr_raw) else 0.0)
                    lg_v = _opt_float(lg_raw[j]) if j < len(lg_raw) else None
                    g_lg_l.append(float("nan") if lg_v is None else lg_v)
                    wlp_v = _opt_float(wlp_raw[j]) if j < len(wlp_raw) else None
                    g_wlp_l.append(float("nan") if wlp_v is None else wlp_v)
                    g_wc_l.append(_safe_float(wc_raw[j], 0.0) if j < len(wc_raw) else 0.0)
                    g_iso_ok.append(True)

        valid_isos = [v for v, ok in zip(g_iso_l, g_iso_ok, strict=True) if ok and math.isfinite(v)]
        has_iso = bool(row.get("has_iso", True)) and (bool(valid_isos) if g_keys else True)
        if has_iso and g_keys and not all(g_iso_ok):
            iso_floor = float(min(valid_isos)) - 1.0
            g_iso_l = [v if ok else iso_floor for v, ok in zip(g_iso_l, g_iso_ok, strict=True)]

        gen_pms3 = np.asarray(g_pm_l, dtype=np.float64) if any(v != 0.0 for v in g_pm_l) else None
        gen_prior = np.asarray(g_pr_l, dtype=np.float64) if any(v != 0.0 for v in g_pr_l) else None
        gen_ll_gen = np.asarray(g_lg_l, dtype=np.float64) if any(math.isfinite(v) for v in g_lg_l) else None
        gen_writer_logp = np.asarray(g_wlp_l, dtype=np.float64) if any(math.isfinite(v) for v in g_wlp_l) else None
        gen_writer_count = np.asarray(g_wc_l, dtype=np.float64) if any(v > 0.0 for v in g_wc_l) else None
        gen_r_slate = np.asarray(g_rs_l, dtype=np.float64) if any(math.isfinite(v) for v in g_rs_l) else None
        gen_r_bilat = np.asarray(g_rb_l, dtype=np.float64) if any(math.isfinite(v) for v in g_rb_l) else None
        gen_explained = np.asarray(g_ex_l, dtype=np.float64) if any(math.isfinite(v) for v in g_ex_l) else None
        gen_ll_obs = np.asarray(g_lo_l, dtype=np.float64) if any(math.isfinite(v) for v in g_lo_l) else None

        queries.append(
            OOFQuery(
                molecule_id=mid,
                truth_key=truth_key,
                stratum=stratum,
                cluster=cluster,
                cat_keys=cat_keys,
                cat_scores=cat_scores,
                cat_iso=cat_iso,
                cat_top1_prior=cat_top1_prior,
                cat_top1_ll_gen=cat_top1_ll_gen,
                cat_anchor_iso_joint=cat_anchor_iso_joint,
                cat_anchor_ll_gen=cat_anchor_ll_gen,
                c1_prob=c1_prob,
                gen_keys=g_keys,
                gen_s1=np.asarray(g_s1_l, dtype=np.float64),
                gen_cross=np.asarray(g_cr_l, dtype=np.float64),
                gen_iso=np.asarray(g_iso_l, dtype=np.float64),
                gen_an=np.asarray(g_an_l, dtype=np.float64),
                gen_pms3=gen_pms3,
                gen_prior=gen_prior,
                gen_ll_gen=gen_ll_gen,
                gen_writer_logp=gen_writer_logp,
                gen_writer_count=gen_writer_count,
                gen_r_slate=gen_r_slate,
                gen_r_bilat=gen_r_bilat,
                gen_explained=gen_explained,
                gen_ll_obs=gen_ll_obs,
                cat_anchor_r_slate=cat_anchor_r_slate,
                cat_anchor_r_bilat=cat_anchor_r_bilat,
                cat_anchor_explained=cat_anchor_explained,
                cat_anchor_ll_obs=cat_anchor_ll_obs,
                has_iso=has_iso,
                cat_explained=cat_explained,
                cat_s1=cat_s1,
                cat_cross=cat_cross,
                cat_an=cat_an,
                c1_hits=c1_hits,
                s2_absent_logit=s2_absent_logit,
            )
        )
    return queries


def _query_top1_extras(q: OOFQuery) -> tuple[float | None, float | None, float | None]:
    if len(q.cat_keys) == 0 or len(q.cat_scores) == 0:
        return None, None, None
    raw_ord = np.argsort(-q.cat_scores, kind="stable")
    top_c = -1
    for ci in raw_ord.tolist():
        if q.cat_keys[ci]:
            top_c = int(ci)
            break
    if top_c < 0:
        return None, None, None
    cat_exp = (
        float(q.cat_explained[top_c])
        if (q.cat_explained is not None and top_c < len(q.cat_explained) and math.isfinite(float(q.cat_explained[top_c])))
        else None
    )
    cat_bag: float | None = None
    if q.cat_s1 is not None and top_c < len(q.cat_s1) and math.isfinite(float(q.cat_s1[top_c])):
        cr_v = (
            float(q.cat_cross[top_c])
            if (q.cat_cross is not None and top_c < len(q.cat_cross) and math.isfinite(float(q.cat_cross[top_c])))
            else 0.0
        )
        cat_bag = float(q.cat_s1[top_c]) + cr_v
    cat_an = (
        float(q.cat_an[top_c])
        if (q.cat_an is not None and top_c < len(q.cat_an) and math.isfinite(float(q.cat_an[top_c])))
        else None
    )
    return cat_exp, cat_bag, cat_an


def prepare_query(
    q: OOFQuery,
    base_params: c3_gate.BayesianInterleaveParams,
    *,
    max_inject: int | None = 12,
    max_rank: int = MAX_RANK,
    c1_replay: C1ReplayConfig | None = None,
) -> PreparedQuery:
    use_c1 = _has_active_c1_hits(q.c1_hits, c1_replay)
    cat_s = q.cat_scores
    cat_i = q.cat_iso
    cat_raw_ord = np.argsort(-cat_s, kind="stable") if len(q.cat_keys) else np.zeros(0, dtype=np.int64)
    c2c3_max_rank = max(max_rank, len(q.cat_keys) + len(q.gen_keys)) if use_c1 else max_rank
    cat_dedup: list[int] = []
    seen_ck: set[str] = set()
    for ci in cat_raw_ord.tolist():
        k = q.cat_keys[ci]
        if k and k not in seen_ck:
            seen_ck.add(k)
            cat_dedup.append(ci)
            if len(cat_dedup) >= c2c3_max_rank:
                break
    cat_ord = np.asarray(cat_dedup, dtype=np.int64)
    cat_keys_ord = [q.cat_keys[int(ci)] for ci in cat_ord.tolist()]
    cat_s_ord = cat_s[cat_ord] if len(cat_ord) else np.zeros(0, dtype=np.float64)
    if use_c1 and c1_replay is not None and q.c1_hits is not None:
        cat_only_keys = _replay_fuse_c1(
            cat_keys_ord,
            cat_s_ord,
            q.c1_hits,
            c1_replay,
            from_probs=False,
            max_rank=max_rank,
        )
        cat_only_rr = _rr_of_keys(cat_only_keys, q.truth_key, max_rank)
    else:
        cat_only_rr = _rr_of_keys(cat_keys_ord, q.truth_key, max_rank)

    def _inactive(fixed_rr_val: float, gen_ks: list[str] | None = None) -> PreparedQuery:
        return PreparedQuery(
            stratum=q.stratum,
            cluster=q.cluster,
            truth_key=q.truth_key,
            cat_only_rr=cat_only_rr,
            fixed_rr=fixed_rr_val,
            active=False,
            cat_keys_ord=cat_keys_ord,
            cat_s_ord=np.zeros(0, dtype=np.float64),
            cat_key_set=frozenset(cat_keys_ord),
            gen_keys_ord=[] if gen_ks is None else gen_ks,
            gen_sc_ord=np.zeros(0, dtype=np.float64),
            c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
            delta_iso=0.0,
            cat_margin_log=0.0,
            cat_top1_prior_pos=0.0,
            pms3_top1_term=0.0,
            ll_deficit=0.0,
            delta_ll_gen=0.0,
            has_ref_ll=False,
            has_delta_ll=False,
            cat_explained_val=0.0,
            has_explained=False,
            delta_bag=0.0,
            has_delta_bag=False,
            delta_an=0.0,
            has_delta_an=False,
            gen_margin_log=0.0,
            has_gen_margin=False,
            softmax_topk=int(base_params.softmax_topk),
            max_inject=max_inject,
            max_rank=max_rank,
            c2c3_max_rank=c2c3_max_rank,
            min_pi=float(base_params.min_pi),
            c1_hits=q.c1_hits if use_c1 else None,
            c1_replay=c1_replay if use_c1 else None,
        )

    if not q.gen_keys or float(q.c1_prob) >= base_params.c1_veto or (max_inject is not None and max_inject <= 0):
        return _inactive(cat_only_rr)

    pm = np.zeros(len(q.gen_s1), dtype=np.float64) if q.gen_pms3 is None else q.gen_pms3
    pr = np.zeros(len(q.gen_s1), dtype=np.float64) if q.gen_prior is None else q.gen_prior
    wlp_z = np.zeros(len(q.gen_s1), dtype=np.float64)
    if q.gen_writer_logp is not None and base_params.w_writer_logp_rank != 0.0:
        wlp_ok = np.isfinite(q.gen_writer_logp)
        if int(wlp_ok.sum()) >= 2:
            wlp_m = float(np.mean(q.gen_writer_logp[wlp_ok]))
            wlp_sd = float(np.std(q.gen_writer_logp[wlp_ok]))
            if wlp_sd > 1e-6:
                wlp_z = np.where(wlp_ok, np.clip((q.gen_writer_logp - wlp_m) / wlp_sd, -4.0, 4.0), 0.0)
    wc_t = (
        np.log1p(np.maximum(q.gen_writer_count, 0.0))
        if (q.gen_writer_count is not None and base_params.w_writer_count_rank != 0.0)
        else np.zeros(len(q.gen_s1), dtype=np.float64)
    )
    w_iso_eff = base_params.w_iso_rank if q.has_iso else 0.0
    w_an_eff = (
        min(float(base_params.w_an_rank), float(base_params.w_an_rank_cap))
        if float(base_params.w_an_rank_cap) > 0.0
        else float(base_params.w_an_rank)
    )
    gen_sc = (
        base_params.w_s1_rank * q.gen_s1
        + base_params.w_cross_rank * q.gen_cross
        + w_iso_eff * q.gen_iso
        + w_an_eff * q.gen_an
        + base_params.w_pms3_rank * pm
        + base_params.w_prior_rank * pr
        + base_params.w_writer_logp_rank * wlp_z
        + base_params.w_writer_count_rank * wc_t
    )
    gen_cap = c2c3_max_rank if max_inject is None else min(c2c3_max_rank, int(max_inject))
    gen_raw_ord = np.argsort(-gen_sc, kind="stable")
    gen_dedup: list[int] = []
    seen_gk: set[str] = set()
    for gi in gen_raw_ord.tolist():
        k = q.gen_keys[gi]
        if k and k not in seen_gk:
            seen_gk.add(k)
            gen_dedup.append(gi)
            if len(gen_dedup) >= gen_cap:
                break
    gen_ord = np.asarray(gen_dedup, dtype=np.int64)
    gen_keys_ord = [q.gen_keys[int(gi)] for gi in gen_ord.tolist()]
    gen_sc_ord = gen_sc[gen_ord] if len(gen_ord) else np.zeros(0, dtype=np.float64)

    if len(gen_ord) == 0:
        return _inactive(cat_only_rr)

    if len(cat_ord) == 0:
        if use_c1 and c1_replay is not None and q.c1_hits is not None:
            p_g0 = c3_gate._softmax(gen_sc_ord, base_params.temp_gen)
            g_fused = _replay_fuse_c1(gen_keys_ord, p_g0, q.c1_hits, c1_replay, from_probs=True, max_rank=max_rank)
            gen_only_rr = _rr_of_keys(g_fused, q.truth_key, max_rank)
        else:
            gen_only_rr = _rr_of_keys(gen_keys_ord, q.truth_key, max_rank)
        return _inactive(gen_only_rr, gen_ks=gen_keys_ord)

    cat_key_set = frozenset(cat_keys_ord)
    c1_hit_keys = (
        {str(h.get("key") or "") for h in q.c1_hits[: c1_replay.top_lib_hits]}
        if (use_c1 and c1_replay is not None and q.c1_hits is not None)
        else set()
    )
    truth_present = bool(q.truth_key and (q.truth_key in cat_key_set or q.truth_key in seen_gk or q.truth_key in c1_hit_keys))
    if not truth_present:
        return _inactive(0.0, gen_ks=gen_keys_ord)

    top_c = int(cat_ord[0])
    top_g = int(gen_ord[0])
    m_scale = max(float(base_params.margin_scale), 1e-6)
    cat_margin = float(cat_s[top_c] - cat_s[int(cat_ord[1])]) if len(cat_ord) >= 2 else 0.0
    cat_margin_log = float(np.log1p(max(cat_margin, 0.0) * m_scale))
    cat_top1_prior_pos = max(float(q.cat_top1_prior), 0.0)
    pms3_top1_term = float(base_params.w_pms3_top1) * float(np.clip(pm[top_g], 0.0, 1.0))

    ref_cat_iso = (
        float(q.cat_anchor_iso_joint)
        if (q.cat_anchor_iso_joint is not None and math.isfinite(float(q.cat_anchor_iso_joint)))
        else float(cat_i[top_c])
    )
    delta_iso = (
        float(q.gen_iso[top_g] - ref_cat_iso)
        if (q.has_iso and math.isfinite(float(q.gen_iso[top_g])) and math.isfinite(ref_cat_iso))
        else 0.0
    )

    ref_ll_gen: float | None = None
    if q.has_iso:
        if q.cat_anchor_ll_gen is not None and math.isfinite(float(q.cat_anchor_ll_gen)):
            ref_ll_gen = float(q.cat_anchor_ll_gen)
        elif q.cat_top1_ll_gen is not None and math.isfinite(float(q.cat_top1_ll_gen)):
            ref_ll_gen = float(q.cat_top1_ll_gen)

    has_ref_ll = bool(q.has_iso and ref_ll_gen is not None and math.isfinite(ref_ll_gen))
    ll_deficit = (
        min(max(0.0, float(base_params.ll_gen_ref) - ref_ll_gen), 6.0)
        if (has_ref_ll and ref_ll_gen is not None)
        else 0.0
    )
    has_delta_ll = bool(
        has_ref_ll
        and ref_ll_gen is not None
        and q.gen_ll_gen is not None
        and top_g < len(q.gen_ll_gen)
        and math.isfinite(float(q.gen_ll_gen[top_g]))
    )
    delta_ll_gen = (
        float(np.clip(float(q.gen_ll_gen[top_g]) - float(ref_ll_gen), -6.0, 6.0))
        if (has_delta_ll and q.gen_ll_gen is not None and ref_ll_gen is not None)
        else 0.0
    )

    cat_exp, cat_bag, cat_an = _query_top1_extras(q)
    ref_explained_v: float | None = None
    if q.has_iso:
        if q.cat_anchor_explained is not None and math.isfinite(float(q.cat_anchor_explained)):
            ref_explained_v = float(q.cat_anchor_explained)
        elif cat_exp is not None and math.isfinite(cat_exp):
            ref_explained_v = float(cat_exp)
    has_explained = bool(q.has_iso and ref_explained_v is not None)
    cat_explained_val = float(np.clip(ref_explained_v, 0.0, 1.0)) if (has_explained and ref_explained_v is not None) else 0.0

    comp_phys_term = 0.0
    delta_explained_v: float | None = None
    if (
        q.has_iso
        and ref_explained_v is not None
        and q.gen_explained is not None
        and top_g < len(q.gen_explained)
        and math.isfinite(float(q.gen_explained[top_g]))
    ):
        delta_explained_v = float(np.clip(float(q.gen_explained[top_g]) - ref_explained_v, -1.0, 1.0))
        if base_params.w_delta_explained != 0.0:
            comp_phys_term += float(base_params.w_delta_explained) * delta_explained_v
    if (
        q.has_iso
        and base_params.w_delta_r_slate != 0.0
        and q.gen_r_slate is not None
        and q.cat_anchor_r_slate is not None
        and top_g < len(q.gen_r_slate)
        and math.isfinite(float(q.gen_r_slate[top_g]))
        and math.isfinite(float(q.cat_anchor_r_slate))
    ):
        comp_phys_term += float(base_params.w_delta_r_slate) * float(
            np.clip(float(q.gen_r_slate[top_g]) - float(q.cat_anchor_r_slate), -6.0, 6.0)
        )
    if (
        q.has_iso
        and base_params.w_delta_r_bilat != 0.0
        and q.gen_r_bilat is not None
        and q.cat_anchor_r_bilat is not None
        and top_g < len(q.gen_r_bilat)
        and math.isfinite(float(q.gen_r_bilat[top_g]))
        and math.isfinite(float(q.cat_anchor_r_bilat))
    ):
        comp_phys_term += float(base_params.w_delta_r_bilat) * float(
            np.clip(float(q.gen_r_bilat[top_g]) - float(q.cat_anchor_r_bilat), -6.0, 6.0)
        )
    if (
        q.has_iso
        and base_params.w_delta_ll_obs != 0.0
        and q.gen_ll_obs is not None
        and q.cat_anchor_ll_obs is not None
        and top_g < len(q.gen_ll_obs)
        and math.isfinite(float(q.gen_ll_obs[top_g]))
        and math.isfinite(float(q.cat_anchor_ll_obs))
    ):
        comp_phys_term += float(base_params.w_delta_ll_obs) * float(
            np.clip(float(q.gen_ll_obs[top_g]) - float(q.cat_anchor_ll_obs), -6.0, 6.0)
        )

    gen_bag = float(q.gen_s1[top_g] + q.gen_cross[top_g])
    has_delta_bag = bool(cat_bag is not None and math.isfinite(cat_bag) and math.isfinite(gen_bag))
    delta_bag = float(np.clip(gen_bag - float(cat_bag), -12.0, 12.0)) if (has_delta_bag and cat_bag is not None) else 0.0

    need_delta_iso = float(base_params.phys_veto_min_delta_iso) > -1e8
    need_delta_ll = float(base_params.phys_veto_min_delta_ll_gen) > -1e8
    need_delta_exp = float(base_params.phys_veto_min_delta_explained) > -1e8
    need_max_cat_exp = float(base_params.phys_veto_max_cat_explained) <= 1.0
    need_delta_bag = float(base_params.phys_veto_min_delta_bag) > -1e8
    phys_vetoed = False
    if not q.has_iso:
        if need_delta_iso or need_delta_ll or need_delta_exp or need_max_cat_exp:
            phys_vetoed = True
    else:
        if need_delta_iso and (
            not math.isfinite(float(q.gen_iso[top_g]))
            or not math.isfinite(ref_cat_iso)
            or delta_iso < float(base_params.phys_veto_min_delta_iso)
        ):
            phys_vetoed = True
        if need_delta_ll and (not has_delta_ll or delta_ll_gen < float(base_params.phys_veto_min_delta_ll_gen)):
            phys_vetoed = True
        if need_delta_exp and (
            delta_explained_v is None or delta_explained_v < float(base_params.phys_veto_min_delta_explained)
        ):
            phys_vetoed = True
        if need_max_cat_exp and (
            ref_explained_v is None or ref_explained_v >= float(base_params.phys_veto_max_cat_explained)
        ):
            phys_vetoed = True
    if need_delta_bag and (not has_delta_bag or delta_bag < float(base_params.phys_veto_min_delta_bag)):
        phys_vetoed = True
    if phys_vetoed and int(base_params.phys_veto_protect_top_k) <= 0:
        return _inactive(cat_only_rr, gen_ks=gen_keys_ord)

    gen_an_v = float(q.gen_an[top_g])
    has_delta_an = bool(cat_an is not None and math.isfinite(cat_an) and math.isfinite(gen_an_v))
    delta_an = float(np.clip(gen_an_v - float(cat_an), -2.0, 2.0)) if (has_delta_an and cat_an is not None) else 0.0

    has_gen_margin = len(gen_ord) >= 2 and math.isfinite(float(gen_sc[top_g] - gen_sc[int(gen_ord[1])]))
    gen_margin_log = (
        float(np.log1p(max(float(gen_sc[top_g] - gen_sc[int(gen_ord[1])]), 0.0) * m_scale))
        if has_gen_margin
        else 0.0
    )
    has_s2_absent = bool(q.s2_absent_logit is not None and math.isfinite(float(q.s2_absent_logit)))
    s2_absent_val = (
        float(np.clip(float(q.s2_absent_logit), -12.0, 12.0))
        if (has_s2_absent and q.s2_absent_logit is not None)
        else 0.0
    )

    return PreparedQuery(
        stratum=q.stratum,
        cluster=q.cluster,
        truth_key=q.truth_key,
        cat_only_rr=cat_only_rr,
        fixed_rr=cat_only_rr,
        active=True,
        cat_keys_ord=cat_keys_ord,
        cat_s_ord=cat_s_ord,
        cat_key_set=cat_key_set,
        gen_keys_ord=gen_keys_ord,
        gen_sc_ord=gen_sc_ord,
        c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
        delta_iso=delta_iso,
        cat_margin_log=cat_margin_log,
        cat_top1_prior_pos=cat_top1_prior_pos,
        pms3_top1_term=pms3_top1_term,
        ll_deficit=ll_deficit,
        delta_ll_gen=delta_ll_gen,
        has_ref_ll=has_ref_ll,
        has_delta_ll=has_delta_ll,
        cat_explained_val=cat_explained_val,
        has_explained=has_explained,
        delta_bag=delta_bag,
        has_delta_bag=has_delta_bag,
        delta_an=delta_an,
        has_delta_an=has_delta_an,
        gen_margin_log=gen_margin_log,
        has_gen_margin=has_gen_margin,
        softmax_topk=int(base_params.softmax_topk),
        max_inject=max_inject,
        max_rank=max_rank,
        c2c3_max_rank=c2c3_max_rank,
        min_pi=float(base_params.min_pi),
        comp_phys_term=comp_phys_term,
        phys_vetoed=phys_vetoed,
        phys_veto_protect_top_k=int(base_params.phys_veto_protect_top_k),
        c1_hits=q.c1_hits if use_c1 else None,
        c1_replay=c1_replay if use_c1 else None,
        s2_absent_val=s2_absent_val,
        has_s2_absent=has_s2_absent,
    )


def _score_and_margin(pq: PreparedQuery, x: np.ndarray, is_c12: bool) -> tuple[float, float]:
    if not pq.active:
        return pq.fixed_rr, 0.0
    bias = float(x[0])
    w_c1_prob = float(x[1])
    w_delta_iso = float(x[2])
    w_cat_ll_deficit = float(x[3])
    w_delta_ll_gen = float(x[4])
    w_cat_margin = float(x[5])
    w_cat_prior = float(x[6])
    w_cat_explained = float(x[7])
    w_delta_bag = float(x[8])
    w_delta_an = float(x[9])
    w_gen_margin = float(x[10])
    temp_cat = float(x[11])
    temp_gen = float(x[12])
    max_pi = float(x[13])
    w_s2_absent = float(x[14])

    logit = (
        bias
        + w_delta_iso * pq.delta_iso
        - w_c1_prob * pq.c1_clipped
        - w_cat_margin * pq.cat_margin_log
        - w_cat_prior * pq.cat_top1_prior_pos
        + pq.pms3_top1_term
        + pq.comp_phys_term
    )
    if pq.has_ref_ll and w_cat_ll_deficit != 0.0:
        logit += w_cat_ll_deficit * pq.ll_deficit
    if pq.has_delta_ll and w_delta_ll_gen != 0.0:
        logit += w_delta_ll_gen * pq.delta_ll_gen
    if pq.has_explained and w_cat_explained != 0.0:
        logit -= w_cat_explained * pq.cat_explained_val
    if pq.has_delta_bag and w_delta_bag != 0.0:
        logit += w_delta_bag * pq.delta_bag
    if pq.has_delta_an and w_delta_an != 0.0:
        logit += w_delta_an * pq.delta_an
    if pq.has_gen_margin and w_gen_margin != 0.0:
        logit += w_gen_margin * pq.gen_margin_log
    if pq.has_s2_absent and w_s2_absent != 0.0:
        logit += w_s2_absent * pq.s2_absent_val

    clamped = -30.0 if logit < -30.0 else (30.0 if logit > 30.0 else logit)
    sig = 1.0 / (1.0 + math.exp(-clamped))
    pi_c3 = pq.min_pi if sig < pq.min_pi else (max_pi if sig > max_pi else sig)

    p_cat = c3_gate._softmax_topk(pq.cat_s_ord, temp_cat, pq.softmax_topk)
    p_gen = c3_gate._softmax(pq.gen_sc_ord, temp_gen)

    one_m = 1.0 - pi_c3
    cat_top_p = float(p_cat[0]) * one_m
    gen_top_p = float(p_gen[0]) * pi_c3
    raw_m = (cat_top_p - gen_top_p) if is_c12 else (gen_top_p - cat_top_p)
    margin = -0.5 if raw_m < -0.5 else (0.25 if raw_m > 0.25 else raw_m)

    comb: dict[str, float] = {}
    for k, p in zip(pq.cat_keys_ord, p_cat.tolist(), strict=True):
        comb[k] = comb.get(k, 0.0) + one_m * p
    for k, p in zip(pq.gen_keys_ord, p_gen.tolist(), strict=True):
        comb[k] = comb.get(k, 0.0) + pi_c3 * p
    ranked = sorted(comb.items(), key=lambda kv: (-kv[1], kv[0]))
    if pq.phys_vetoed and pq.phys_veto_protect_top_k > 0:
        prot_k = min(pq.phys_veto_protect_top_k, len(pq.cat_keys_ord))
        prot_keys = pq.cat_keys_ord[:prot_k]
        prot_set = set(prot_keys)
        prot_head = [(k, float(comb[k])) for k in prot_keys]
        min_prot_p = min((p for _, p in prot_head), default=0.0)
        tail_cat = [(k, float(p)) for k, p in ranked if k in pq.cat_key_set and k not in prot_set]
        tail_c3 = [(k, float(p)) for k, p in ranked if k not in pq.cat_key_set]
        if tail_c3:
            if min_prot_p <= 0.0:
                tail_c3 = []
            else:
                max_c3_p = max(p for _, p in tail_c3)
                if max_c3_p >= min_prot_p:
                    scale_c3 = (min_prot_p * 0.999) / max_c3_p
                    tail_c3 = [(k, p * scale_c3) for k, p in tail_c3]
        tail_merged = sorted(tail_cat + tail_c3, key=lambda kv: (-kv[1], kv[0]))
        ranked = prot_head + tail_merged
        tot_p = sum(p for _, p in ranked)
        if tot_p > 0.0:
            ranked = [(k, p / tot_p) for k, p in ranked]

    if pq.max_inject is None:
        c2c3_out = ranked[: pq.c2c3_max_rank]
    else:
        c2c3_out = []
        n_inj = 0
        for k, p in ranked:
            if len(c2c3_out) >= pq.c2c3_max_rank:
                break
            if k not in pq.cat_key_set:
                if n_inj >= pq.max_inject:
                    continue
                n_inj += 1
            c2c3_out.append((k, p))

    if pq.c1_replay is not None and pq.c1_hits is not None:
        k_c2c3 = [k for k, _ in c2c3_out]
        p_c2c3 = np.array([p for _, p in c2c3_out], dtype=np.float64)
        final_keys = _replay_fuse_c1(
            k_c2c3,
            p_c2c3,
            pq.c1_hits,
            pq.c1_replay,
            from_probs=True,
            max_rank=pq.max_rank,
        )
        return _rr_of_keys(final_keys, pq.truth_key, pq.max_rank), margin

    truth = pq.truth_key
    for pos, (k, _) in enumerate(c2c3_out[: pq.max_rank], 1):
        if k == truth:
            return 1.0 / float(pos), margin
    return 0.0, margin


def score_prepared_query(pq: PreparedQuery, x: np.ndarray) -> float:
    return _score_and_margin(pq, x, False)[0]


def evaluate_prepared(
    prepared: Sequence[PreparedQuery],
    x: np.ndarray | None,
    weights: dict[str, float],
    c12_set: frozenset[str],
    *,
    cat_only_c12: float | None = None,
) -> dict[str, object]:
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    rrs = np.zeros(len(prepared), dtype=np.float64)
    c12_m_sum = 0.0
    c12_m_cnt = 0
    c3_m_sum = 0.0
    c3_m_cnt = 0
    for i, pq in enumerate(prepared):
        s = pq.stratum
        is_c12 = s in c12_set
        if x is None:
            rr = pq.cat_only_rr
        else:
            rr, m_val = _score_and_margin(pq, x, is_c12)
            if pq.active:
                if is_c12:
                    c12_m_sum += m_val
                    c12_m_cnt += 1
                else:
                    c3_m_sum += m_val
                    c3_m_cnt += 1
        rrs[i] = rr
        sums[s] = sums.get(s, 0.0) + rr
        cnts[s] = cnts.get(s, 0) + 1
    by_stratum = {s: sums[s] / cnts[s] for s in sorted(cnts)}
    lb_num = sum(weights.get(s, 0.0) * by_stratum[s] for s in by_stratum)
    lb_den = sum(weights.get(s, 0.0) for s in by_stratum)
    lb_prb = lb_num / lb_den if lb_den > 0.0 else float(np.mean(rrs)) if len(rrs) else 0.0

    c12_num = sum(weights.get(s, 0.0) * by_stratum[s] for s in by_stratum if s in c12_set)
    c12_den = sum(weights.get(s, 0.0) for s in by_stratum if s in c12_set)
    c12_rr = c12_num / c12_den if c12_den > 0.0 else 0.0
    base_c12 = c12_rr if cat_only_c12 is None else float(cat_only_c12)
    c12_margin = c12_m_sum / c12_m_cnt if c12_m_cnt > 0 else 0.0
    c3_margin = c3_m_sum / c3_m_cnt if c3_m_cnt > 0 else 0.0
    return {
        "lb_prb": float(lb_prb),
        "c12_rr": float(c12_rr),
        "delta_c12": float(c12_rr - base_c12),
        "margin": float(2.0 * c12_margin + c3_margin),
        "by_stratum": by_stratum,
        "counts": cnts,
        "rrs": rrs,
    }


def params_to_vec(params: c3_gate.BayesianInterleaveParams) -> np.ndarray:
    return np.array([float(getattr(params, name)) for name in PARAM_NAMES], dtype=np.float64)


def clamp_vec(
    x: np.ndarray,
    bounds: Sequence[tuple[float, float]],
    *,
    min_pi: float,
) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    max_pi_idx = PARAM_INDEX["max_pi"]
    for j, (lo, hi) in enumerate(bounds):
        eff_lo = max(lo, min_pi + 0.05) if j == max_pi_idx else lo
        out[j] = float(np.clip(out[j], eff_lo, hi))
    return out


def vec_to_params(
    x: np.ndarray,
    base_params: c3_gate.BayesianInterleaveParams,
    bounds: Sequence[tuple[float, float]] = DEFAULT_BOUNDS,
) -> c3_gate.BayesianInterleaveParams:
    c = clamp_vec(x, bounds, min_pi=float(base_params.min_pi))
    updates = {name: float(c[j]) for j, name in enumerate(PARAM_NAMES)}
    return replace(base_params, **updates)


def assign_cluster_folds(queries: Sequence[OOFQuery | PreparedQuery], n_folds: int = 5) -> np.ndarray:
    n = len(queries)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    by_cluster: dict[str, list[int]] = {}
    for i, q in enumerate(queries):
        by_cluster.setdefault(q.cluster, []).append(i)
    eff_folds = max(1, min(int(n_folds), len(by_cluster)))
    clusters_meta: list[tuple[str, int, str, list[int]]] = []
    for cid, idxs in by_cluster.items():
        cnt = Counter(queries[i].stratum for i in idxs)
        dom_s = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        clusters_meta.append((dom_s, -len(idxs), cid, idxs))
    clusters_meta.sort()

    fold_stratum_cnt: list[Counter[str]] = [Counter() for _ in range(eff_folds)]
    fold_total: list[int] = [0] * eff_folds
    fold_ids = np.zeros(n, dtype=np.int64)
    for dom_s, _, _, idxs in clusters_meta:
        best_f = min(range(eff_folds), key=lambda f: (fold_stratum_cnt[f][dom_s], fold_total[f], f))
        for i in idxs:
            fold_ids[i] = best_f
            fold_stratum_cnt[best_f][queries[i].stratum] += 1
        fold_total[best_f] += len(idxs)
    return fold_ids


def _active_dim_indices(prepared: Sequence[PreparedQuery]) -> list[int]:
    act_q = [pq for pq in prepared if pq.active]
    if not act_q:
        return []
    dims: list[int] = [PARAM_INDEX["bias"], PARAM_INDEX["max_pi"], PARAM_INDEX["temp_cat"], PARAM_INDEX["temp_gen"]]
    if any(pq.c1_clipped > 0.0 for pq in act_q):
        dims.append(PARAM_INDEX["w_c1_prob"])
    if any(pq.delta_iso != 0.0 for pq in act_q):
        dims.append(PARAM_INDEX["w_delta_iso"])
    if any(pq.has_ref_ll for pq in act_q):
        dims.append(PARAM_INDEX["w_cat_ll_deficit"])
    if any(pq.has_delta_ll for pq in act_q):
        dims.append(PARAM_INDEX["w_delta_ll_gen"])
    if any(pq.cat_margin_log > 0.0 for pq in act_q):
        dims.append(PARAM_INDEX["w_cat_margin"])
    if any(pq.cat_top1_prior_pos > 0.0 for pq in act_q):
        dims.append(PARAM_INDEX["w_cat_prior"])
    if any(pq.has_explained for pq in act_q):
        dims.append(PARAM_INDEX["w_cat_explained"])
    if any(pq.has_delta_bag for pq in act_q):
        dims.append(PARAM_INDEX["w_delta_bag"])
    if any(pq.has_delta_an for pq in act_q):
        dims.append(PARAM_INDEX["w_delta_an"])
    if any(pq.has_gen_margin for pq in act_q):
        dims.append(PARAM_INDEX["w_gen_margin"])
    if any(pq.has_s2_absent for pq in act_q):
        dims.append(PARAM_INDEX["w_s2_absent"])
    return sorted(set(dims))


def _validate_max_c12_tax(max_c12_tax: float) -> float:
    val = float(max_c12_tax)
    if not math.isfinite(val) or val < 0.0 or val > DEFAULT_MAX_C12_TAX + 1e-12:
        raise ValueError(f"max_c12_tax must be in [0.0, {DEFAULT_MAX_C12_TAX}], got {max_c12_tax!r}")
    return min(val, DEFAULT_MAX_C12_TAX)


def fit_params_on_prepared(
    prepared: Sequence[PreparedQuery],
    base_params: c3_gate.BayesianInterleaveParams,
    weights: dict[str, float],
    c12_set: frozenset[str],
    *,
    max_c12_tax: float = DEFAULT_MAX_C12_TAX,
    bounds: Sequence[tuple[float, float]] = DEFAULT_BOUNDS,
    max_nm_iter: int = 220,
) -> tuple[c3_gate.BayesianInterleaveParams, dict[str, object]]:
    tax_lim = _validate_max_c12_tax(max_c12_tax)
    base_cat = evaluate_prepared(prepared, None, weights, c12_set)
    cat_only_c12 = float(base_cat["c12_rr"])
    x_base = clamp_vec(params_to_vec(base_params), bounds, min_pi=float(base_params.min_pi))
    spans = np.array([hi - lo for lo, hi in bounds], dtype=np.float64)
    active_dims = _active_dim_indices(prepared)
    active_set = set(active_dims)
    max_pi_idx = PARAM_INDEX["max_pi"]

    def _mask_inactive(vec: np.ndarray) -> np.ndarray:
        out = clamp_vec(vec, bounds, min_pi=float(base_params.min_pi))
        for j in range(len(out)):
            if j not in active_set:
                out[j] = x_base[j]
        return out

    def _eval(vec: np.ndarray) -> tuple[float, float, float, float, float, np.ndarray]:
        xc = _mask_inactive(vec)
        res = evaluate_prepared(prepared, xc, weights, c12_set, cat_only_c12=cat_only_c12)
        lb = float(res["lb_prb"])
        dc12 = float(res["delta_c12"])
        margin = float(res["margin"])
        viol = max(0.0, -tax_lim - dc12)
        reg = 1e-6 * float(np.sum(((xc - x_base) / np.maximum(spans, 1e-6)) ** 2))
        pen = 50.0 * viol + 500.0 * (viol * viol)
        score = lb - pen + 1e-4 * min(dc12, 0.0) + 2e-4 * margin - reg
        return score, lb, dc12, margin, viol, xc

    def _seed(**overrides: float) -> np.ndarray:
        v = x_base.copy()
        for k, val in overrides.items():
            if k in PARAM_INDEX:
                v[PARAM_INDEX[k]] = float(val)
        return _mask_inactive(v)

    t_c0 = float(x_base[PARAM_INDEX["temp_cat"]])
    t_g0 = float(x_base[PARAM_INDEX["temp_gen"]])
    starts_raw: list[np.ndarray] = [
        x_base.copy(),
        _seed(bias=-8.0, w_c1_prob=28.0, w_delta_iso=0.0, w_cat_ll_deficit=0.0, w_delta_ll_gen=0.0, max_pi=0.10),
        _seed(bias=-5.0, w_c1_prob=18.0, w_delta_iso=0.9, w_cat_ll_deficit=0.0, w_delta_ll_gen=0.0, max_pi=0.65),
        _seed(bias=-3.0, w_c1_prob=12.0, w_delta_iso=0.9, w_cat_ll_deficit=1.0, w_delta_ll_gen=0.5, max_pi=0.75),
        _seed(bias=-3.5, w_c1_prob=14.0, w_delta_iso=0.9, w_cat_ll_deficit=1.5, w_delta_ll_gen=1.0, max_pi=0.85),
        _seed(bias=-4.0, w_c1_prob=16.0, w_delta_iso=0.9, w_cat_ll_deficit=2.0, w_delta_ll_gen=1.5, max_pi=0.85),
        _seed(bias=-2.5, w_c1_prob=10.0, w_delta_iso=0.9, w_cat_ll_deficit=1.5, w_delta_ll_gen=1.5, max_pi=0.85),
        _seed(bias=-2.0, w_c1_prob=12.0, w_delta_iso=1.2, w_cat_ll_deficit=2.0, w_delta_ll_gen=1.0, max_pi=0.85),
        _seed(bias=-3.5, w_c1_prob=15.0, w_delta_iso=0.5, w_cat_ll_deficit=2.5, w_delta_ll_gen=2.0, max_pi=0.90),
        _seed(bias=-4.5, w_c1_prob=20.0, w_delta_iso=0.5, w_cat_ll_deficit=3.0, w_delta_ll_gen=1.5, max_pi=0.85),
        _seed(bias=-3.0, w_c1_prob=14.0, w_delta_iso=0.5, w_cat_ll_deficit=1.5, w_delta_ll_gen=1.5, w_cat_explained=2.0, w_delta_bag=0.3, w_delta_an=2.0, w_gen_margin=0.5, max_pi=0.85),
        _seed(bias=-2.5, w_c1_prob=14.0, w_delta_iso=0.5, w_cat_ll_deficit=1.5, w_delta_ll_gen=1.5, w_cat_explained=3.0, w_cat_margin=1.0, temp_cat=max(0.5, t_c0 * 0.7), temp_gen=max(0.5, t_g0 * 0.7), max_pi=0.85),
        _seed(bias=-3.5, w_c1_prob=12.0, w_delta_iso=0.9, w_cat_ll_deficit=2.0, w_delta_ll_gen=0.0, temp_cat=1.0, temp_gen=1.0, max_pi=0.80),
        _seed(bias=-3.5, w_c1_prob=12.0, w_delta_iso=0.9, w_cat_ll_deficit=0.0, w_delta_ll_gen=2.0, temp_cat=1.5, temp_gen=1.5, max_pi=0.80),
        _seed(bias=-4.0, w_c1_prob=18.0, w_delta_iso=0.3, w_cat_ll_deficit=1.8, w_delta_ll_gen=1.8, w_delta_bag=0.5, w_delta_an=4.0, max_pi=0.85),
        _seed(bias=-2.2, w_c1_prob=10.0, w_delta_iso=0.9, w_cat_ll_deficit=0.5, w_delta_ll_gen=0.5, max_pi=0.60),
        _seed(bias=-2.5, w_c1_prob=14.0, w_delta_iso=0.5, w_cat_ll_deficit=1.0, w_delta_ll_gen=1.0, w_s2_absent=0.8, max_pi=0.85),
        _seed(bias=-1.5, w_c1_prob=14.0, w_delta_iso=0.3, w_cat_ll_deficit=0.5, w_delta_ll_gen=0.5, w_s2_absent=1.5, max_pi=0.90),
    ]

    best_feas: tuple[float, float, float, float, np.ndarray] | None = None
    best_any: tuple[float, float, float, float, float, np.ndarray] | None = None

    def _record(score: float, lb: float, dc12: float, margin: float, viol: float, xc: np.ndarray) -> None:
        nonlocal best_feas, best_any
        del score
        reg = 1e-6 * float(np.sum(((xc - x_base) / np.maximum(spans, 1e-6)) ** 2))
        if viol <= 1e-12:
            key = (lb, dc12, margin, -reg)
            if best_feas is None or key > (best_feas[0], best_feas[1], best_feas[2], best_feas[3]):
                best_feas = (lb, dc12, margin, -reg, xc.copy())
        key_any = (-viol, lb, dc12, margin, -reg)
        if best_any is None or key_any > (best_any[0], best_any[1], best_any[2], best_any[3], best_any[4]):
            best_any = (-viol, lb, dc12, margin, -reg, xc.copy())

    scored_starts: list[tuple[float, np.ndarray]] = []
    for sv in starts_raw:
        sc, lb, dc12, margin, viol, xc = _eval(sv)
        _record(sc, lb, dc12, margin, viol, xc)
        scored_starts.append((sc, xc))
    scored_starts.sort(key=lambda t: -t[0])

    def _coord_search(start_x: np.ndarray, step_fracs: Sequence[float]) -> tuple[float, np.ndarray]:
        cur_sc, cur_lb, cur_dc12, cur_m, cur_viol, cur_x = _eval(start_x)
        _record(cur_sc, cur_lb, cur_dc12, cur_m, cur_viol, cur_x)
        for frac in step_fracs:
            for _ in range(2):
                improved = False
                for j in active_dims:
                    delta = frac * spans[j]
                    for sgn in (1.0, -1.0):
                        cand = cur_x.copy()
                        cand[j] = cur_x[j] + sgn * delta
                        sc, lb, dc12, margin, viol, xc = _eval(cand)
                        _record(sc, lb, dc12, margin, viol, xc)
                        if sc > cur_sc + 1e-9:
                            cur_sc, cur_x = sc, xc
                            improved = True
                if not improved:
                    break
        return cur_sc, cur_x

    top_seeds: list[np.ndarray] = []
    for _, sx in scored_starts:
        if all(float(np.linalg.norm((sx - prev) / np.maximum(spans, 1e-6))) > 0.05 for prev in top_seeds):
            top_seeds.append(sx)
        if len(top_seeds) >= 4:
            break

    refined: list[tuple[float, np.ndarray]] = []
    for sx in top_seeds:
        sc_c, x_c = _coord_search(sx, (0.20, 0.08, 0.03))
        refined.append((sc_c, x_c))
    refined.sort(key=lambda t: -t[0])

    if active_dims:
        k_act = len(active_dims)
        for _, x_init in refined[:2]:
            sub_init = np.array([x_init[j] for j in active_dims], dtype=np.float64)
            simplex = np.tile(sub_init, (k_act + 1, 1))
            for pos, j in enumerate(active_dims):
                step = 0.08 * spans[j]
                lo, hi = bounds[j]
                eff_lo = max(lo, float(base_params.min_pi) + 0.05) if j == max_pi_idx else lo
                cand_j = sub_init[pos] + step
                if cand_j > hi:
                    cand_j = max(eff_lo, sub_init[pos] - step)
                simplex[pos + 1, pos] = cand_j

            def _nm_obj(sub_v: np.ndarray, base_full: np.ndarray = x_init) -> float:
                full_v = base_full.copy()
                for pos_i, dim_j in enumerate(active_dims):
                    full_v[dim_j] = float(sub_v[pos_i])
                sc, lb, dc12, margin, viol, xc = _eval(full_v)
                _record(sc, lb, dc12, margin, viol, xc)
                return -sc

            nm_res = minimize(
                _nm_obj,
                sub_init,
                method="Nelder-Mead",
                options={"initial_simplex": simplex, "maxiter": int(max_nm_iter), "xatol": 1e-3, "fatol": 1e-5},
            )
            full_nm = x_init.copy()
            for pos_i, dim_j in enumerate(active_dims):
                full_nm[dim_j] = float(nm_res.x[pos_i])
            _coord_search(full_nm, (0.03, 0.01))

    if best_feas is not None:
        best_x = best_feas[4]
        feasible = True
    elif best_any is not None:
        best_x = best_any[5]
        feasible = False
    else:
        best_x = x_base
        feasible = True

    final_params = vec_to_params(best_x, base_params, bounds)
    final_eval = evaluate_prepared(prepared, best_x, weights, c12_set, cat_only_c12=cat_only_c12)
    return final_params, {
        "feasible": feasible,
        "lb_prb": float(final_eval["lb_prb"]),
        "c12_rr": float(final_eval["c12_rr"]),
        "delta_c12": float(final_eval["delta_c12"]),
        "by_stratum": final_eval["by_stratum"],
    }


def calibrate_c3_gate(
    queries: Sequence[OOFQuery],
    *,
    base_params: c3_gate.BayesianInterleaveParams = c3_gate.DEFAULT_BAYESIAN_INTERLEAVE,
    n_folds: int = 5,
    max_c12_tax: float = DEFAULT_MAX_C12_TAX,
    c3_weight: float = 0.28,
    max_inject: int | None = 12,
    max_rank: int = MAX_RANK,
    bounds: Sequence[tuple[float, float]] = DEFAULT_BOUNDS,
    max_nm_iter: int = 220,
    c1_replay: C1ReplayConfig | None = None,
) -> tuple[c3_gate.BayesianInterleaveParams, dict[str, object]]:
    if not queries:
        raise ValueError("queries must be non-empty")
    tax_lim = _validate_max_c12_tax(max_c12_tax)
    weights, c12_set, use_fine = resolve_stratum_weights([q.stratum for q in queries], c3_weight=c3_weight)
    prepared = [
        prepare_query(q, base_params, max_inject=max_inject, max_rank=max_rank, c1_replay=c1_replay)
        for q in queries
    ]
    cat_eval = evaluate_prepared(prepared, None, weights, c12_set)
    cat_only_c12 = float(cat_eval["c12_rr"])
    def_vec = clamp_vec(params_to_vec(base_params), bounds, min_pi=float(base_params.min_pi))
    default_eval = evaluate_prepared(prepared, def_vec, weights, c12_set, cat_only_c12=cat_only_c12)

    fold_ids = assign_cluster_folds(prepared, n_folds=n_folds)
    uniq_folds = sorted(set(fold_ids.tolist()))
    oof_rrs = np.zeros(len(prepared), dtype=np.float64)
    fold_reports: list[dict[str, object]] = []

    if len(uniq_folds) >= 2:
        for fk in uniq_folds:
            tr = [prepared[i] for i in range(len(prepared)) if int(fold_ids[i]) != fk]
            va_idx = [i for i in range(len(prepared)) if int(fold_ids[i]) == fk]
            va = [prepared[i] for i in va_idx]
            f_params, f_tr_info = fit_params_on_prepared(
                tr,
                base_params,
                weights,
                c12_set,
                max_c12_tax=tax_lim,
                bounds=bounds,
                max_nm_iter=max_nm_iter,
            )
            f_vec = params_to_vec(f_params)
            va_cat = evaluate_prepared(va, None, weights, c12_set)
            va_ev = evaluate_prepared(va, f_vec, weights, c12_set, cat_only_c12=float(va_cat["c12_rr"]))
            for local_j, global_i in enumerate(va_idx):
                oof_rrs[global_i] = float(va_ev["rrs"][local_j])
            fold_reports.append(
                {
                    "fold": int(fk),
                    "n_train": len(tr),
                    "n_val": len(va),
                    "train_feasible": bool(f_tr_info["feasible"]),
                    "train_lb_prb": float(f_tr_info["lb_prb"]),
                    "train_delta_c12": float(f_tr_info["delta_c12"]),
                    "val_lb_prb": float(va_ev["lb_prb"]),
                    "val_delta_c12": float(va_ev["delta_c12"]),
                    "params": {k: float(getattr(f_params, k)) for k in PARAM_NAMES},
                }
            )
    else:
        final_single, single_info = fit_params_on_prepared(
            prepared,
            base_params,
            weights,
            c12_set,
            max_c12_tax=tax_lim,
            bounds=bounds,
            max_nm_iter=max_nm_iter,
        )
        ev_s = evaluate_prepared(prepared, params_to_vec(final_single), weights, c12_set, cat_only_c12=cat_only_c12)
        oof_rrs[:] = ev_s["rrs"]
        fold_reports.append(
            {
                "fold": 0,
                "n_train": len(prepared),
                "n_val": len(prepared),
                "train_feasible": bool(single_info["feasible"]),
                "train_lb_prb": float(single_info["lb_prb"]),
                "train_delta_c12": float(single_info["delta_c12"]),
                "val_lb_prb": float(ev_s["lb_prb"]),
                "val_delta_c12": float(ev_s["delta_c12"]),
                "params": {k: float(getattr(final_single, k)) for k in PARAM_NAMES},
            }
        )

    oof_sums: dict[str, float] = {}
    oof_cnts: dict[str, int] = {}
    for i, pq in enumerate(prepared):
        oof_sums[pq.stratum] = oof_sums.get(pq.stratum, 0.0) + float(oof_rrs[i])
        oof_cnts[pq.stratum] = oof_cnts.get(pq.stratum, 0) + 1
    oof_by_stratum = {s: oof_sums[s] / oof_cnts[s] for s in sorted(oof_cnts)}
    lb_den = sum(weights.get(s, 0.0) for s in oof_by_stratum)
    oof_lb_prb = (
        sum(weights.get(s, 0.0) * oof_by_stratum[s] for s in oof_by_stratum) / lb_den
        if lb_den > 0.0
        else float(np.mean(oof_rrs))
    )
    c12_den = sum(weights.get(s, 0.0) for s in oof_by_stratum if s in c12_set)
    oof_c12_rr = (
        sum(weights.get(s, 0.0) * oof_by_stratum[s] for s in oof_by_stratum if s in c12_set) / c12_den
        if c12_den > 0.0
        else 0.0
    )
    oof_delta_c12 = float(oof_c12_rr - cat_only_c12)

    final_params, full_info = fit_params_on_prepared(
        prepared,
        base_params,
        weights,
        c12_set,
        max_c12_tax=tax_lim,
        bounds=bounds,
        max_nm_iter=max_nm_iter,
    )

    direct_rrs = np.zeros(len(queries), dtype=np.float64)
    for i, q in enumerate(queries):
        use_c1 = _has_active_c1_hits(q.c1_hits, c1_replay)
        c2c3_max_rank = max(max_rank, len(q.cat_keys) + len(q.gen_keys)) if use_c1 else max_rank
        cat_exp, cat_bag, cat_an = _query_top1_extras(q)
        probs = c3_gate.interleave_c3_bayesian_probs(
            q.cat_keys,
            q.cat_scores,
            q.cat_iso,
            q.gen_keys,
            q.gen_s1,
            q.gen_cross,
            q.gen_iso,
            q.gen_an,
            gen_pms3=q.gen_pms3,
            gen_prior=q.gen_prior,
            gen_writer_logp=q.gen_writer_logp,
            gen_writer_count=q.gen_writer_count,
            c1_prob=q.c1_prob,
            cat_top1_prior=q.cat_top1_prior,
            cat_anchor_iso_joint=q.cat_anchor_iso_joint,
            cat_top1_ll_gen=q.cat_top1_ll_gen,
            gen_ll_gen=q.gen_ll_gen,
            cat_anchor_ll_gen=q.cat_anchor_ll_gen,
            cat_top1_explained=cat_exp,
            cat_top1_bag=cat_bag,
            cat_top1_an=cat_an,
            gen_r_slate=q.gen_r_slate,
            gen_r_bilat=q.gen_r_bilat,
            gen_explained=q.gen_explained,
            gen_ll_obs=q.gen_ll_obs,
            cat_anchor_r_slate=q.cat_anchor_r_slate,
            cat_anchor_r_bilat=q.cat_anchor_r_bilat,
            cat_anchor_explained=q.cat_anchor_explained,
            cat_anchor_ll_obs=q.cat_anchor_ll_obs,
            s2_absent_logit=q.s2_absent_logit,
            has_iso=q.has_iso,
            max_inject=max_inject,
            max_rank=c2c3_max_rank,
            params=final_params,
        )
        if use_c1 and c1_replay is not None and q.c1_hits is not None:
            k_c = [k for k, _ in probs]
            p_c = np.array([p for _, p in probs], dtype=np.float64)
            fused_keys = _replay_fuse_c1(k_c, p_c, q.c1_hits, c1_replay, from_probs=True, max_rank=max_rank)
            direct_rrs[i] = _rr_of_keys(fused_keys, q.truth_key, max_rank)
        else:
            direct_rrs[i] = _rr_of_keys([k for k, _ in probs], q.truth_key, max_rank)
    fast_final = evaluate_prepared(prepared, params_to_vec(final_params), weights, c12_set, cat_only_c12=cat_only_c12)
    parity_max_diff = float(np.max(np.abs(direct_rrs - fast_final["rrs"])))

    report: dict[str, object] = {
        "n_queries": len(queries),
        "n_clusters": len({q.cluster for q in queries}),
        "n_folds": len(uniq_folds),
        "use_fine_strata": use_fine,
        "c1_replay_enabled": c1_replay is not None,
        "c3_weight": float(c3_weight),
        "max_c12_tax": tax_lim,
        "counts": cat_eval["counts"],
        "cat_only": {
            "lb_prb": float(cat_eval["lb_prb"]),
            "c12_rr": cat_only_c12,
            "by_stratum": cat_eval["by_stratum"],
        },
        "default_params": {
            "lb_prb": float(default_eval["lb_prb"]),
            "c12_rr": float(default_eval["c12_rr"]),
            "delta_c12": float(default_eval["delta_c12"]),
            "by_stratum": default_eval["by_stratum"],
        },
        "oof_cv": {
            "lb_prb": float(oof_lb_prb),
            "c12_rr": float(oof_c12_rr),
            "delta_c12": oof_delta_c12,
            "by_stratum": oof_by_stratum,
        },
        "full_fit": full_info,
        "parity_max_diff": parity_max_diff,
        "folds": fold_reports,
        "final_params": asdict(final_params),
    }
    return final_params, report


def write_c3_gate_json(params: c3_gate.BayesianInterleaveParams, out_path: Path | str) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(params), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def fit_trigger_gate_from_oof(
    paths: Sequence[Path | str],
    *,
    target_recall: float = 0.95,
    C: float = 0.3,
    n_splits: int = 5,
) -> tuple[c3_gate.C3TriggerGate, dict[str, float]]:
    frames = [pl.read_parquet(Path(p)) for p in paths]
    if not frames:
        raise ValueError("at least one input parquet is required")
    df = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
    cols = set(df.columns)
    feats_list: list[list[float]] = []
    y_list: list[int] = []
    cl_list: list[str] = []
    for row in df.iter_rows(named=True):
        s_raw = str(row.get("stratum") or "").strip().lower()
        is_c3 = int(s_raw.startswith("c3") or s_raw.startswith("abs"))
        cl_raw = row.get("cluster") if "cluster" in cols else row.get("cluster_id")
        cl_s = str(cl_raw) if (cl_raw is not None and str(cl_raw)) else str(row.get("molecule_id") or "")
        cat_keys = _parse_seq(row.get("cat_keys"))
        cat_scores = [_safe_float(v, float("nan")) for v in _parse_seq(row.get("cat_scores"))]
        top_idx = 0
        if cat_scores:
            ord_s = sorted(
                range(len(cat_scores)),
                key=lambda k: -(cat_scores[k] if math.isfinite(cat_scores[k]) else -1e30),
            )
            top_idx = ord_s[0]
            margin_v = (
                float(cat_scores[ord_s[0]] - cat_scores[ord_s[1]])
                if (len(ord_s) >= 2 and math.isfinite(cat_scores[ord_s[0]]) and math.isfinite(cat_scores[ord_s[1]]))
                else float("nan")
            )
        else:
            margin_v = float("nan")

        def _top_arr(col_name: str, _row: dict = row, _top_idx: int = top_idx) -> float:
            if col_name not in cols:
                return float("nan")
            seq = _parse_seq(_row.get(col_name))
            if _top_idx < len(seq):
                got = _opt_float(seq[_top_idx])
                return float("nan") if got is None else got
            return float("nan")

        ll_gen_v = _opt_float(row.get("cat_top1_ll_gen"))
        if ll_gen_v is None:
            ll_gen_v = _top_arr("cat_iso_ll_gen")
        prior_v = _opt_float(row.get("cat_top1_prior"))
        if prior_v is None:
            prior_v = _top_arr("cat_prior")
        feats_list.append(
            [
                _safe_float(row.get("c1_prob"), float("nan")),
                float("nan") if ll_gen_v is None else float(ll_gen_v),
                _top_arr("cat_iso_ll_miss"),
                float("nan") if prior_v is None else float(prior_v),
                _top_arr("cat_s1"),
                _top_arr("cat_cross"),
                _top_arr("cat_iso_explained"),
                _top_arr("cat_iso_bilat"),
                _top_arr("cat_iso_slate"),
                margin_v,
                math.log1p(len(cat_keys)),
                _safe_float(row.get("s2_absent_logit"), float("nan")) if "s2_absent_logit" in cols else float("nan"),
            ]
        )
        y_list.append(is_c3)
        cl_list.append(cl_s)
    return c3_gate.fit_c3_trigger_gate(
        np.asarray(feats_list, dtype=np.float64),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(cl_list),
        target_recall=float(target_recall),
        C=float(C),
        n_splits=int(n_splits),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, action="append", required=True)
    ap.add_argument("--gen-cands", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--out-trigger-gate", type=Path, default=None)
    ap.add_argument("--trigger-target-recall", type=float, default=0.95)
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--base-params", type=Path, default=None)
    ap.add_argument("--c1-gate", type=Path, default=None)
    ap.add_argument(
        "--c1-mode",
        choices=("mixture", "bayes_odds", "bayes_product", "bayes_log_odds"),
        default="bayes_odds",
    )
    ap.add_argument("--c1-eps-cat", type=float, default=0.25)
    ap.add_argument("--c1-top-lib", type=int, default=10)
    ap.add_argument("--c1-log-odds-weight", type=float, default=1.5)
    ap.add_argument("--c1-log-odds-bias", type=float, default=0.0)
    ap.add_argument("--c1-log-odds-gap-scale", type=float, default=1.5)
    ap.add_argument("--c1-log-odds-cap", type=float, default=12.0)
    ap.add_argument("--w-bag", type=float, default=0.25)
    ap.add_argument("--w-cross", type=float, default=1.0)
    ap.add_argument("--w-iso", type=float, default=1.0)
    ap.add_argument("--w-an", type=float, default=6.0)
    ap.add_argument("--w-an-rank-cap", type=float, default=0.0)
    ap.add_argument("--c1-veto", type=float, default=None)
    ap.add_argument("--w-delta-r-slate", type=float, default=None)
    ap.add_argument("--w-delta-r-bilat", type=float, default=None)
    ap.add_argument("--w-delta-explained", type=float, default=None)
    ap.add_argument("--w-delta-ll-obs", type=float, default=None)
    ap.add_argument("--phys-veto-min-delta-iso", type=float, default=None)
    ap.add_argument("--phys-veto-min-delta-ll-gen", type=float, default=None)
    ap.add_argument("--phys-veto-min-delta-bag", type=float, default=None)
    ap.add_argument("--phys-veto-min-delta-explained", type=float, default=None)
    ap.add_argument("--phys-veto-max-cat-explained", type=float, default=None)
    ap.add_argument("--phys-veto-protect-top-k", type=int, default=None)
    ap.add_argument("--neural-temp", type=float, default=None)
    ap.add_argument("--ll-gen-ref", type=float, default=None)
    ap.add_argument("--softmax-topk", type=int, default=25)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-c12-tax", type=float, default=DEFAULT_MAX_C12_TAX)
    ap.add_argument("--c3-weight", type=float, default=0.28)
    ap.add_argument("--max-inject", type=int, default=12)
    ap.add_argument("--max-rank", type=int, default=MAX_RANK)
    ap.add_argument("--max-nm-iter", type=int, default=220)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    if args.base_params is not None:
        raw = json.loads(args.base_params.read_text(encoding="utf-8"))
        base_params = c3_gate.BayesianInterleaveParams(**raw)
    else:
        scaled = c3_gate.scale_bayesian_params(
            c3_gate.DEFAULT_BAYESIAN_INTERLEAVE,
            w_bag=float(args.w_bag),
            w_iso=float(args.w_iso),
            w_an=float(args.w_an),
            neural_temp=args.neural_temp,
        )
        base_params = align_gen_rank_weights(
            scaled,
            w_bag=float(args.w_bag),
            w_cross=float(args.w_cross),
            w_iso=float(args.w_iso),
            w_an=float(args.w_an),
        )
    if args.ll_gen_ref is not None:
        base_params = replace(base_params, ll_gen_ref=float(args.ll_gen_ref))
    if args.c1_veto is not None:
        base_params = replace(base_params, c1_veto=float(args.c1_veto))
    if float(args.w_an_rank_cap) > 0.0:
        base_params = replace(base_params, w_an_rank_cap=float(args.w_an_rank_cap))
    for arg_k, field_k in (
        ("w_delta_r_slate", "w_delta_r_slate"),
        ("w_delta_r_bilat", "w_delta_r_bilat"),
        ("w_delta_explained", "w_delta_explained"),
        ("w_delta_ll_obs", "w_delta_ll_obs"),
        ("phys_veto_min_delta_iso", "phys_veto_min_delta_iso"),
        ("phys_veto_min_delta_ll_gen", "phys_veto_min_delta_ll_gen"),
        ("phys_veto_min_delta_bag", "phys_veto_min_delta_bag"),
        ("phys_veto_min_delta_explained", "phys_veto_min_delta_explained"),
        ("phys_veto_max_cat_explained", "phys_veto_max_cat_explained"),
    ):
        val = getattr(args, arg_k, None)
        if val is not None:
            base_params = replace(base_params, **{field_k: float(val)})
    if args.phys_veto_protect_top_k is not None:
        base_params = replace(base_params, phys_veto_protect_top_k=int(args.phys_veto_protect_top_k))
    base_params = replace(base_params, softmax_topk=int(args.softmax_topk))

    c1_replay = load_c1_replay_config(
        args.c1_gate,
        mode=str(args.c1_mode),
        eps_cat=float(args.c1_eps_cat),
        top_lib_hits=int(args.c1_top_lib),
        log_odds_weight=float(args.c1_log_odds_weight),
        log_odds_bias=float(args.c1_log_odds_bias),
        log_odds_gap_scale=float(args.c1_log_odds_gap_scale),
        log_odds_cap=float(args.c1_log_odds_cap),
    )

    queries = load_oof_queries(args.input, gen_cands_path=args.gen_cands)
    final_params, report = calibrate_c3_gate(
        queries,
        base_params=base_params,
        n_folds=int(args.n_folds),
        max_c12_tax=float(args.max_c12_tax),
        c3_weight=float(args.c3_weight),
        max_inject=int(args.max_inject) if args.max_inject > 0 else None,
        max_rank=int(args.max_rank),
        max_nm_iter=int(args.max_nm_iter),
        c1_replay=c1_replay,
    )
    write_c3_gate_json(final_params, args.out)
    if args.out_trigger_gate is not None:
        trig_gate, trig_metrics = fit_trigger_gate_from_oof(
            args.input,
            target_recall=float(args.trigger_target_recall),
            n_splits=int(args.n_folds),
        )
        c3_gate.save_c3_trigger_gate(trig_gate, args.out_trigger_gate)
        report["trigger_gate"] = trig_metrics
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    oof = report["oof_cv"]
    cat_o = report["cat_only"]
    def_o = report["default_params"]
    print(
        f"n={report['n_queries']} clusters={report['n_clusters']} folds={report['n_folds']} "
        f"cat_only_lb={cat_o['lb_prb']:.4f} default_lb={def_o['lb_prb']:.4f} "
        f"oof_lb={oof['lb_prb']:.4f} oof_delta_c12={oof['delta_c12']:+.5f} "
        f"parity={report['parity_max_diff']:.2e}"
    )
    print(f"wrote {args.out}")
    return report


if __name__ == "__main__":
    main()
