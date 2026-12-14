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
from casmi.pipeline.crossfit import c3_gate, lb_calibrate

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
    "max_pi",
)
DEFAULT_BOUNDS: tuple[tuple[float, float], ...] = (
    (-8.0, 2.0),
    (2.0, 30.0),
    (0.0, 4.0),
    (0.0, 4.0),
    (0.0, 4.0),
    (0.10, 0.95),
)
DEFAULT_MAX_C12_TAX = 0.002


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
    has_iso: bool = True


@dataclass(frozen=True)
class PreparedQuery:
    stratum: str
    cluster: str
    truth_key: str
    cat_only_rr: float
    fixed_rr: float
    active: bool
    cat_keys_ord: list[str]
    p_cat: np.ndarray
    cat_key_set: frozenset[str]
    gen_keys_ord: list[str]
    p_gen: np.ndarray
    c1_clipped: float
    delta_iso: float
    fixed_logit: float
    ll_deficit: float
    delta_ll_gen: float
    has_ref_ll: bool
    has_delta_ll: bool
    max_inject: int | None
    max_rank: int
    min_pi: float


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

        cat_top1_prior = _safe_float(row.get("cat_top1_prior"), 0.0)
        cat_top1_ll_gen = _opt_float(row.get("cat_top1_ll_gen"))
        cat_anchor_iso_joint = _opt_float(row.get("cat_anchor_iso_joint"))
        cat_anchor_ll_gen = _opt_float(row.get("cat_anchor_ll_gen"))
        if cat_anchor_ll_gen is None:
            cat_anchor_ll_gen = _opt_float(row.get("cat_anchor_ll_gen_joint"))
        c1_prob = _safe_float(row.get("c1_prob"), 0.0)

        gen_cands_raw = _parse_seq(row.get("gen_cands"))
        g_keys: list[str] = []
        g_s1_l: list[float] = []
        g_cr_l: list[float] = []
        g_iso_l: list[float] = []
        g_an_l: list[float] = []
        g_pm_l: list[float] = []
        g_pr_l: list[float] = []
        g_lg_l: list[float] = []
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
                    g_iso_ok.append(True)

        valid_isos = [v for v, ok in zip(g_iso_l, g_iso_ok, strict=True) if ok and math.isfinite(v)]
        has_iso = bool(row.get("has_iso", True)) and (bool(valid_isos) if g_keys else True)
        if has_iso and g_keys and not all(g_iso_ok):
            iso_floor = float(min(valid_isos)) - 1.0
            g_iso_l = [v if ok else iso_floor for v, ok in zip(g_iso_l, g_iso_ok, strict=True)]

        gen_pms3 = np.asarray(g_pm_l, dtype=np.float64) if any(v != 0.0 for v in g_pm_l) else None
        gen_prior = np.asarray(g_pr_l, dtype=np.float64) if any(v != 0.0 for v in g_pr_l) else None
        gen_ll_gen = np.asarray(g_lg_l, dtype=np.float64) if any(math.isfinite(v) for v in g_lg_l) else None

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
                has_iso=has_iso,
            )
        )
    return queries


def prepare_query(
    q: OOFQuery,
    base_params: c3_gate.BayesianInterleaveParams,
    *,
    max_inject: int | None = 12,
    max_rank: int = MAX_RANK,
) -> PreparedQuery:
    cat_s = q.cat_scores
    cat_i = q.cat_iso
    cat_raw_ord = np.argsort(-cat_s, kind="stable") if len(q.cat_keys) else np.zeros(0, dtype=np.int64)
    cat_dedup: list[int] = []
    seen_ck: set[str] = set()
    for ci in cat_raw_ord.tolist():
        k = q.cat_keys[ci]
        if k and k not in seen_ck:
            seen_ck.add(k)
            cat_dedup.append(ci)
            if len(cat_dedup) >= max_rank:
                break
    cat_ord = np.asarray(cat_dedup, dtype=np.int64)
    cat_keys_ord = [q.cat_keys[int(ci)] for ci in cat_ord.tolist()]
    cat_only_rr = _rr_of_keys(cat_keys_ord, q.truth_key, max_rank)

    if not q.gen_keys or float(q.c1_prob) >= base_params.c1_veto or (max_inject is not None and max_inject <= 0):
        return PreparedQuery(
            stratum=q.stratum,
            cluster=q.cluster,
            truth_key=q.truth_key,
            cat_only_rr=cat_only_rr,
            fixed_rr=cat_only_rr,
            active=False,
            cat_keys_ord=cat_keys_ord,
            p_cat=np.zeros(0, dtype=np.float64),
            cat_key_set=frozenset(cat_keys_ord),
            gen_keys_ord=[],
            p_gen=np.zeros(0, dtype=np.float64),
            c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
            delta_iso=0.0,
            fixed_logit=0.0,
            ll_deficit=0.0,
            delta_ll_gen=0.0,
            has_ref_ll=False,
            has_delta_ll=False,
            max_inject=max_inject,
            max_rank=max_rank,
            min_pi=float(base_params.min_pi),
        )

    pm = np.zeros(len(q.gen_s1), dtype=np.float64) if q.gen_pms3 is None else q.gen_pms3
    pr = np.zeros(len(q.gen_s1), dtype=np.float64) if q.gen_prior is None else q.gen_prior
    w_iso_eff = base_params.w_iso_rank if q.has_iso else 0.0
    gen_sc = (
        base_params.w_s1_rank * q.gen_s1
        + base_params.w_cross_rank * q.gen_cross
        + w_iso_eff * q.gen_iso
        + base_params.w_an_rank * q.gen_an
        + base_params.w_pms3_rank * pm
        + base_params.w_prior_rank * pr
    )
    gen_cap = max_rank if max_inject is None else min(max_rank, int(max_inject))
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

    if len(gen_ord) == 0:
        return PreparedQuery(
            stratum=q.stratum,
            cluster=q.cluster,
            truth_key=q.truth_key,
            cat_only_rr=cat_only_rr,
            fixed_rr=cat_only_rr,
            active=False,
            cat_keys_ord=cat_keys_ord,
            p_cat=np.zeros(0, dtype=np.float64),
            cat_key_set=frozenset(cat_keys_ord),
            gen_keys_ord=[],
            p_gen=np.zeros(0, dtype=np.float64),
            c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
            delta_iso=0.0,
            fixed_logit=0.0,
            ll_deficit=0.0,
            delta_ll_gen=0.0,
            has_ref_ll=False,
            has_delta_ll=False,
            max_inject=max_inject,
            max_rank=max_rank,
            min_pi=float(base_params.min_pi),
        )

    if len(cat_ord) == 0:
        gen_only_rr = _rr_of_keys(gen_keys_ord, q.truth_key, max_rank)
        return PreparedQuery(
            stratum=q.stratum,
            cluster=q.cluster,
            truth_key=q.truth_key,
            cat_only_rr=0.0,
            fixed_rr=gen_only_rr,
            active=False,
            cat_keys_ord=[],
            p_cat=np.zeros(0, dtype=np.float64),
            cat_key_set=frozenset(),
            gen_keys_ord=gen_keys_ord,
            p_gen=np.zeros(0, dtype=np.float64),
            c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
            delta_iso=0.0,
            fixed_logit=0.0,
            ll_deficit=0.0,
            delta_ll_gen=0.0,
            has_ref_ll=False,
            has_delta_ll=False,
            max_inject=max_inject,
            max_rank=max_rank,
            min_pi=float(base_params.min_pi),
        )

    cat_key_set = frozenset(cat_keys_ord)
    truth_present = bool(q.truth_key and (q.truth_key in cat_key_set or q.truth_key in seen_gk))
    if not truth_present:
        return PreparedQuery(
            stratum=q.stratum,
            cluster=q.cluster,
            truth_key=q.truth_key,
            cat_only_rr=0.0,
            fixed_rr=0.0,
            active=False,
            cat_keys_ord=cat_keys_ord,
            p_cat=np.zeros(0, dtype=np.float64),
            cat_key_set=cat_key_set,
            gen_keys_ord=gen_keys_ord,
            p_gen=np.zeros(0, dtype=np.float64),
            c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
            delta_iso=0.0,
            fixed_logit=0.0,
            ll_deficit=0.0,
            delta_ll_gen=0.0,
            has_ref_ll=False,
            has_delta_ll=False,
            max_inject=max_inject,
            max_rank=max_rank,
            min_pi=float(base_params.min_pi),
        )

    top_c = int(cat_ord[0])
    top_g = int(gen_ord[0])
    cat_margin = float(cat_s[top_c] - cat_s[int(cat_ord[1])]) if len(cat_ord) >= 2 else 0.0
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
    fixed_logit = (
        -base_params.w_cat_margin * float(np.log1p(max(cat_margin, 0.0) * max(float(base_params.margin_scale), 1e-6)))
        - base_params.w_cat_prior * max(float(q.cat_top1_prior), 0.0)
        + base_params.w_pms3_top1 * float(np.clip(pm[top_g], 0.0, 1.0))
    )
    ref_ll_gen: float | None = None
    if q.has_iso:
        if q.cat_anchor_ll_gen is not None and math.isfinite(float(q.cat_anchor_ll_gen)):
            ref_ll_gen = float(q.cat_anchor_ll_gen)
        elif q.cat_top1_ll_gen is not None and math.isfinite(float(q.cat_top1_ll_gen)):
            ref_ll_gen = float(q.cat_top1_ll_gen)

    has_ref_ll = bool(q.has_iso and ref_ll_gen is not None and math.isfinite(ref_ll_gen))
    ll_deficit = min(max(0.0, float(base_params.ll_gen_ref) - ref_ll_gen), 6.0) if (has_ref_ll and ref_ll_gen is not None) else 0.0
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

    p_cat = c3_gate._softmax(cat_s[cat_ord], base_params.temp_cat)
    p_gen = c3_gate._softmax(gen_sc[gen_ord], base_params.temp_gen)
    return PreparedQuery(
        stratum=q.stratum,
        cluster=q.cluster,
        truth_key=q.truth_key,
        cat_only_rr=cat_only_rr,
        fixed_rr=cat_only_rr,
        active=True,
        cat_keys_ord=cat_keys_ord,
        p_cat=p_cat,
        cat_key_set=cat_key_set,
        gen_keys_ord=gen_keys_ord,
        p_gen=p_gen,
        c1_clipped=float(np.clip(q.c1_prob, 0.0, 1.0)),
        delta_iso=delta_iso,
        fixed_logit=fixed_logit,
        ll_deficit=ll_deficit,
        delta_ll_gen=delta_ll_gen,
        has_ref_ll=has_ref_ll,
        has_delta_ll=has_delta_ll,
        max_inject=max_inject,
        max_rank=max_rank,
        min_pi=float(base_params.min_pi),
    )


def _score_and_margin(pq: PreparedQuery, x: np.ndarray, is_c12: bool) -> tuple[float, float]:
    if not pq.active:
        return pq.fixed_rr, 0.0
    bias, w_c1_prob, w_delta_iso, w_cat_ll_deficit, w_delta_ll_gen, max_pi = (
        float(x[0]),
        float(x[1]),
        float(x[2]),
        float(x[3]),
        float(x[4]),
        float(x[5]),
    )
    logit = bias + w_delta_iso * pq.delta_iso - w_c1_prob * pq.c1_clipped + pq.fixed_logit
    if pq.has_ref_ll and w_cat_ll_deficit != 0.0:
        logit += w_cat_ll_deficit * pq.ll_deficit
    if pq.has_delta_ll and w_delta_ll_gen != 0.0:
        logit += w_delta_ll_gen * pq.delta_ll_gen
    clamped = -30.0 if logit < -30.0 else (30.0 if logit > 30.0 else logit)
    sig = 1.0 / (1.0 + math.exp(-clamped))
    pi_c3 = pq.min_pi if sig < pq.min_pi else (max_pi if sig > max_pi else sig)

    one_m = 1.0 - pi_c3
    cat_top_p = float(pq.p_cat[0]) * one_m
    gen_top_p = float(pq.p_gen[0]) * pi_c3
    raw_m = (cat_top_p - gen_top_p) if is_c12 else (gen_top_p - cat_top_p)
    margin = -0.5 if raw_m < -0.5 else (0.25 if raw_m > 0.25 else raw_m)

    comb: dict[str, float] = {}
    for k, p in zip(pq.cat_keys_ord, pq.p_cat.tolist(), strict=True):
        comb[k] = comb.get(k, 0.0) + one_m * p
    for k, p in zip(pq.gen_keys_ord, pq.p_gen.tolist(), strict=True):
        comb[k] = comb.get(k, 0.0) + pi_c3 * p
    ranked = sorted(comb.items(), key=lambda kv: (-kv[1], kv[0]))

    truth = pq.truth_key
    if pq.max_inject is None:
        for pos, (k, _) in enumerate(ranked[: pq.max_rank], 1):
            if k == truth:
                return 1.0 / float(pos), margin
        return 0.0, margin
    rank_pos = 0
    n_inj = 0
    for k, _ in ranked:
        if rank_pos >= pq.max_rank:
            break
        if k not in pq.cat_key_set:
            if n_inj >= pq.max_inject:
                continue
            n_inj += 1
        rank_pos += 1
        if k == truth:
            return 1.0 / float(rank_pos), margin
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
    return np.array(
        [
            float(params.bias),
            float(params.w_c1_prob),
            float(params.w_delta_iso),
            float(params.w_cat_ll_deficit),
            float(params.w_delta_ll_gen),
            float(params.max_pi),
        ],
        dtype=np.float64,
    )


def clamp_vec(
    x: np.ndarray,
    bounds: Sequence[tuple[float, float]],
    *,
    min_pi: float,
) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    for j, (lo, hi) in enumerate(bounds):
        eff_lo = max(lo, min_pi + 0.05) if j == 5 else lo
        out[j] = float(np.clip(out[j], eff_lo, hi))
    return out


def vec_to_params(
    x: np.ndarray,
    base_params: c3_gate.BayesianInterleaveParams,
    bounds: Sequence[tuple[float, float]] = DEFAULT_BOUNDS,
) -> c3_gate.BayesianInterleaveParams:
    c = clamp_vec(x, bounds, min_pi=float(base_params.min_pi))
    return replace(
        base_params,
        bias=float(c[0]),
        w_c1_prob=float(c[1]),
        w_delta_iso=float(c[2]),
        w_cat_ll_deficit=float(c[3]),
        w_delta_ll_gen=float(c[4]),
        max_pi=float(c[5]),
    )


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
    base_cat = evaluate_prepared(prepared, None, weights, c12_set)
    cat_only_c12 = float(base_cat["c12_rr"])
    x_base = clamp_vec(params_to_vec(base_params), bounds, min_pi=float(base_params.min_pi))
    spans = np.array([hi - lo for lo, hi in bounds], dtype=np.float64)

    def _eval(vec: np.ndarray) -> tuple[float, float, float, float, float, np.ndarray]:
        xc = clamp_vec(vec, bounds, min_pi=float(base_params.min_pi))
        res = evaluate_prepared(prepared, xc, weights, c12_set, cat_only_c12=cat_only_c12)
        lb = float(res["lb_prb"])
        dc12 = float(res["delta_c12"])
        margin = float(res["margin"])
        viol = max(0.0, -float(max_c12_tax) - dc12)
        reg = 1e-6 * float(np.sum(((xc - x_base) / np.maximum(spans, 1e-6)) ** 2))
        pen = 50.0 * viol + 500.0 * (viol * viol)
        score = lb - pen + 1e-4 * min(dc12, 0.0) + 2e-4 * margin - reg
        return score, lb, dc12, margin, viol, xc

    starts_raw: list[np.ndarray] = [
        x_base.copy(),
        np.array([-5.0, 18.0, 0.9, 0.0, 0.0, 0.65], dtype=np.float64),
        np.array([-3.0, 12.0, 0.9, 1.0, 0.5, 0.75], dtype=np.float64),
        np.array([-3.5, 14.0, 0.9, 1.5, 1.0, 0.85], dtype=np.float64),
        np.array([-4.0, 16.0, 0.9, 2.0, 1.5, 0.85], dtype=np.float64),
        np.array([-2.5, 10.0, 0.9, 1.5, 1.5, 0.85], dtype=np.float64),
        np.array([-2.0, 12.0, 1.2, 2.0, 1.0, 0.85], dtype=np.float64),
        np.array([-3.5, 15.0, 0.5, 2.5, 2.0, 0.90], dtype=np.float64),
        np.array([-4.5, 20.0, 0.5, 3.0, 1.5, 0.85], dtype=np.float64),
        np.array([-1.5, 14.0, 0.9, 0.5, 1.5, 0.80], dtype=np.float64),
        np.array([-3.0, 10.0, 1.5, 0.0, 2.0, 0.85], dtype=np.float64),
        np.array([-6.0, 20.0, 0.9, 2.5, 1.0, 0.75], dtype=np.float64),
        np.array([-2.2, 10.0, 0.9, 0.5, 0.5, 0.60], dtype=np.float64),
        np.array([-3.5, 12.0, 0.9, 2.0, 0.0, 0.80], dtype=np.float64),
        np.array([-3.5, 12.0, 0.9, 0.0, 2.0, 0.80], dtype=np.float64),
        np.array([-4.0, 18.0, 0.3, 1.8, 1.8, 0.85], dtype=np.float64),
    ]

    best_feas: tuple[float, float, float, float, np.ndarray] | None = None
    best_any: tuple[float, float, float, float, float, np.ndarray] | None = None

    def _record(score: float, lb: float, dc12: float, margin: float, viol: float, xc: np.ndarray) -> None:
        nonlocal best_feas, best_any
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
                for j in range(len(cur_x)):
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

    for _, x_init in refined[:2]:
        simplex = np.tile(x_init, (len(x_init) + 1, 1))
        for j in range(len(x_init)):
            step = 0.08 * spans[j]
            lo, hi = bounds[j]
            eff_lo = max(lo, float(base_params.min_pi) + 0.05) if j == 5 else lo
            cand_j = x_init[j] + step
            if cand_j > hi:
                cand_j = max(eff_lo, x_init[j] - step)
            simplex[j + 1, j] = cand_j

        def _nm_obj(v: np.ndarray) -> float:
            sc, lb, dc12, margin, viol, xc = _eval(v)
            _record(sc, lb, dc12, margin, viol, xc)
            return -sc

        nm_res = minimize(
            _nm_obj,
            x_init,
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": int(max_nm_iter), "xatol": 1e-3, "fatol": 1e-5},
        )
        _coord_search(np.asarray(nm_res.x, dtype=np.float64), (0.03, 0.01))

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
) -> tuple[c3_gate.BayesianInterleaveParams, dict[str, object]]:
    if not queries:
        raise ValueError("queries must be non-empty")
    weights, c12_set, use_fine = resolve_stratum_weights([q.stratum for q in queries], c3_weight=c3_weight)
    prepared = [prepare_query(q, base_params, max_inject=max_inject, max_rank=max_rank) for q in queries]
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
                max_c12_tax=max_c12_tax,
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
            max_c12_tax=max_c12_tax,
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
        max_c12_tax=max_c12_tax,
        bounds=bounds,
        max_nm_iter=max_nm_iter,
    )

    direct_rrs = np.zeros(len(queries), dtype=np.float64)
    for i, q in enumerate(queries):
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
            c1_prob=q.c1_prob,
            cat_top1_prior=q.cat_top1_prior,
            cat_anchor_iso_joint=q.cat_anchor_iso_joint,
            cat_top1_ll_gen=q.cat_top1_ll_gen,
            gen_ll_gen=q.gen_ll_gen,
            cat_anchor_ll_gen=q.cat_anchor_ll_gen,
            has_iso=q.has_iso,
            max_inject=max_inject,
            max_rank=max_rank,
            params=final_params,
        )
        direct_rrs[i] = _rr_of_keys([k for k, _ in probs], q.truth_key, max_rank)
    fast_final = evaluate_prepared(prepared, params_to_vec(final_params), weights, c12_set, cat_only_c12=cat_only_c12)
    parity_max_diff = float(np.max(np.abs(direct_rrs - fast_final["rrs"])))

    report: dict[str, object] = {
        "n_queries": len(queries),
        "n_clusters": len({q.cluster for q in queries}),
        "n_folds": len(uniq_folds),
        "use_fine_strata": use_fine,
        "c3_weight": float(c3_weight),
        "max_c12_tax": float(max_c12_tax),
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, action="append", required=True)
    ap.add_argument("--gen-cands", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--base-params", type=Path, default=None)
    ap.add_argument("--w-bag", type=float, default=1.0)
    ap.add_argument("--w-iso", type=float, default=4.0)
    ap.add_argument("--neural-temp", type=float, default=None)
    ap.add_argument("--ll-gen-ref", type=float, default=None)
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
        base_params = c3_gate.scale_bayesian_params(
            c3_gate.DEFAULT_BAYESIAN_INTERLEAVE,
            w_bag=float(args.w_bag),
            w_iso=float(args.w_iso),
            neural_temp=args.neural_temp,
        )
    if args.ll_gen_ref is not None:
        base_params = replace(base_params, ll_gen_ref=float(args.ll_gen_ref))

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
    )
    write_c3_gate_json(final_params, args.out)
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
