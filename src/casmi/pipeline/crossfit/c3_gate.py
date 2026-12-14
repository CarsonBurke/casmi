from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class C3GateParams:
    base_pen: float = 2.0
    w_c1_prob: float = 12.0
    w_cat_iso: float = 1.5
    w_cat_prior: float = 0.75
    iso_floor_margin: float = 0.8
    iso_floor_pen: float = 6.0


DEFAULT_C3_GATE = C3GateParams()


def c3_candidate_scores(
    gen_s1: np.ndarray,
    gen_cross: np.ndarray,
    gen_iso: np.ndarray,
    gen_an: np.ndarray,
    *,
    w_iso: float = 4.0,
    w_an: float = 24.0,
    c1_prob: float = 0.0,
    cat_top1_iso: float = 0.0,
    cat_top1_prior: float = 0.0,
    params: C3GateParams = DEFAULT_C3_GATE,
) -> np.ndarray:
    n = len(gen_s1)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    raw = (
        np.asarray(gen_s1, dtype=np.float64)
        + np.asarray(gen_cross, dtype=np.float64)
        + w_iso * np.asarray(gen_iso, dtype=np.float64)
        + w_an * np.asarray(gen_an, dtype=np.float64)
    )
    bag_pen = (
        params.base_pen
        + params.w_c1_prob * float(np.clip(c1_prob, 0.0, 1.0))
        + params.w_cat_iso * max(float(cat_top1_iso), 0.0)
        + params.w_cat_prior * max(float(cat_top1_prior), 0.0)
    )
    iso_deficit = np.maximum(0.0, (float(cat_top1_iso) - params.iso_floor_margin) - np.asarray(gen_iso, dtype=np.float64))
    return raw - bag_pen - params.iso_floor_pen * iso_deficit


@dataclass(frozen=True)
class PostFusionSpliceParams:
    protect_slots: int = 4
    promote_max: int = 2
    promote_c1_max: float = 0.20
    promote_tot_margin: float = 12.0
    promote_iso_margin: float = 3.5
    promote_cat_iso_max: float = 5.0
    w_s1_rank: float = 1.0
    w_cross_rank: float = 0.30
    w_iso_rank: float = 2.0
    w_an_rank: float = 24.0
    w_pms3_rank: float = 12.0
    w_prior_rank: float = 0.0
    interleave_cap: int = 8


DEFAULT_SPLICE_PARAMS = PostFusionSpliceParams()


def splice_c3_post_fusion(
    cat_ranked: list[str],
    cat_top1_sc: float,
    cat_top1_iso: float,
    gen_keys: list[str],
    gen_s1: np.ndarray,
    gen_cross: np.ndarray,
    gen_iso: np.ndarray,
    gen_an: np.ndarray,
    *,
    gen_pms3: np.ndarray | None = None,
    gen_prior: np.ndarray | None = None,
    w_bag: float = 1.0,
    w_cross: float = 1.0,
    w_iso: float = 4.0,
    w_an: float | None = None,
    c1_prob: float = 0.0,
    max_rank: int = 25,
    params: PostFusionSpliceParams = DEFAULT_SPLICE_PARAMS,
) -> list[str]:
    if not gen_keys:
        return cat_ranked[:max_rank]
    s1 = np.asarray(gen_s1, dtype=np.float64)
    cr = np.asarray(gen_cross, dtype=np.float64)
    iso = np.asarray(gen_iso, dtype=np.float64)
    an = np.asarray(gen_an, dtype=np.float64)
    pm = np.zeros(len(s1), dtype=np.float64) if gen_pms3 is None else np.asarray(gen_pms3, dtype=np.float64)
    pr = np.zeros(len(s1), dtype=np.float64) if gen_prior is None else np.asarray(gen_prior, dtype=np.float64)
    gen_rank_sc = (
        params.w_s1_rank * s1
        + params.w_cross_rank * cr
        + params.w_iso_rank * iso
        + params.w_an_rank * an
        + params.w_pms3_rank * pm
        + params.w_prior_rank * pr
    )
    eff_w_an = params.w_an_rank if w_an is None else float(w_an)
    gen_raw = (
        float(w_bag) * (s1 + float(w_cross) * cr)
        + float(w_iso) * iso
        + eff_w_an * an
        + params.w_pms3_rank * pm
        + params.w_prior_rank * pr
    )
    order = np.argsort(-gen_rank_sc)
    protected = set(cat_ranked[: params.protect_slots])
    can_promote = (float(c1_prob) < params.promote_c1_max) and (float(cat_top1_iso) <= params.promote_cat_iso_max)
    promote: list[str] = []
    rest: list[str] = []
    for j in order.tolist():
        k = gen_keys[j]
        if k in protected:
            continue
        if (
            can_promote
            and len(promote) < params.promote_max
            and (float(gen_raw[j]) - float(cat_top1_sc)) >= params.promote_tot_margin
            and (float(iso[j]) - float(cat_top1_iso)) >= params.promote_iso_margin
        ):
            promote.append(k)
        else:
            rest.append(k)

    seen: set[str] = set()
    out: list[str] = []
    for k in promote:
        if k not in seen:
            out.append(k)
            seen.add(k)
    for k in cat_ranked[: params.protect_slots]:
        if k not in seen:
            out.append(k)
            seen.add(k)
    gi, ci = 0, params.protect_slots
    while len(out) < max_rank and (gi < len(rest) or ci < len(cat_ranked)):
        if gi < len(rest) and gi < params.interleave_cap:
            if rest[gi] not in seen:
                out.append(rest[gi])
                seen.add(rest[gi])
            gi += 1
        if len(out) < max_rank and ci < len(cat_ranked):
            if cat_ranked[ci] not in seen:
                out.append(cat_ranked[ci])
                seen.add(cat_ranked[ci])
            ci += 1
        elif gi >= params.interleave_cap and gi < len(rest):
            if rest[gi] not in seen:
                out.append(rest[gi])
                seen.add(rest[gi])
            gi += 1
    return out[:max_rank]


@dataclass(frozen=True)
class BayesianInterleaveParams:
    bias: float = -2.2
    w_delta_iso: float = 0.90
    w_c1_prob: float = 10.0
    w_cat_margin: float = 0.65
    w_cat_prior: float = 0.45
    w_pms3_top1: float = 3.0
    c1_veto: float = 0.85
    min_pi: float = 0.02
    max_pi: float = 0.85
    temp_cat: float = 3.0
    temp_gen: float = 3.0
    w_s1_rank: float = 0.35
    w_cross_rank: float = 0.08
    w_iso_rank: float = 4.0
    w_an_rank: float = 18.0
    w_pms3_rank: float = 20.0
    w_prior_rank: float = 1.5
    w_writer_logp_rank: float = 0.0
    w_writer_count_rank: float = 0.0
    margin_scale: float = 1.0
    w_cat_ll_deficit: float = 0.0
    w_delta_ll_gen: float = 0.0
    ll_gen_ref: float = 0.75
    w_cat_explained: float = 0.0
    w_delta_bag: float = 0.0
    w_delta_an: float = 0.0
    w_gen_margin: float = 0.0
    w_delta_r_slate: float = 0.0
    w_delta_r_bilat: float = 0.0
    w_delta_explained: float = 0.0
    w_delta_ll_obs: float = 0.0
    w_s2_absent: float = 0.0
    w_an_rank_cap: float = 0.0
    phys_veto_min_delta_iso: float = -1e9
    phys_veto_min_delta_ll_gen: float = -1e9
    phys_veto_min_delta_bag: float = -1e9
    phys_veto_min_delta_explained: float = -1e9
    phys_veto_max_cat_explained: float = 1e9
    phys_veto_protect_top_k: int = 0
    softmax_topk: int = 25


DEFAULT_BAYESIAN_INTERLEAVE = BayesianInterleaveParams()


def scale_bayesian_params(
    params: BayesianInterleaveParams,
    *,
    w_bag: float = 1.0,
    w_iso: float = 4.0,
    w_an: float = 24.0,
    alpha_prior: float = 0.0,
    neural_temp: float | None = None,
) -> BayesianInterleaveParams:
    del w_an, alpha_prior
    if float(w_iso) > 0.0:
        scale = float(w_iso) / 4.0
    elif float(w_bag) > 0.0:
        scale = float(w_bag)
    else:
        scale = 1.0
    if abs(scale - 1.0) <= 1e-12 and neural_temp is None:
        return params
    temp_cat = float(params.temp_cat) * scale
    if neural_temp is not None and math.isfinite(float(neural_temp)) and float(neural_temp) > 0.0:
        temp_cat = 1.0 / float(neural_temp)
    return BayesianInterleaveParams(
        bias=params.bias,
        w_delta_iso=params.w_delta_iso,
        w_c1_prob=params.w_c1_prob,
        w_cat_margin=params.w_cat_margin,
        w_cat_prior=params.w_cat_prior,
        w_pms3_top1=params.w_pms3_top1,
        c1_veto=params.c1_veto,
        min_pi=params.min_pi,
        max_pi=params.max_pi,
        temp_cat=temp_cat,
        temp_gen=float(params.temp_gen) * scale,
        w_s1_rank=float(params.w_s1_rank) * scale,
        w_cross_rank=float(params.w_cross_rank) * scale,
        w_iso_rank=float(params.w_iso_rank) * scale,
        w_an_rank=float(params.w_an_rank) * scale,
        w_pms3_rank=float(params.w_pms3_rank) * scale,
        w_prior_rank=float(params.w_prior_rank) * scale,
        w_writer_logp_rank=float(params.w_writer_logp_rank) * scale,
        w_writer_count_rank=float(params.w_writer_count_rank) * scale,
        margin_scale=float(params.margin_scale) / scale,
        w_cat_ll_deficit=params.w_cat_ll_deficit,
        w_delta_ll_gen=params.w_delta_ll_gen,
        ll_gen_ref=params.ll_gen_ref,
        w_cat_explained=params.w_cat_explained,
        w_delta_bag=params.w_delta_bag,
        w_delta_an=params.w_delta_an,
        w_gen_margin=params.w_gen_margin,
        w_delta_r_slate=params.w_delta_r_slate,
        w_delta_r_bilat=params.w_delta_r_bilat,
        w_delta_explained=params.w_delta_explained,
        w_delta_ll_obs=params.w_delta_ll_obs,
        w_s2_absent=params.w_s2_absent,
        w_an_rank_cap=float(params.w_an_rank_cap) * scale if params.w_an_rank_cap > 0.0 else 0.0,
        phys_veto_min_delta_iso=params.phys_veto_min_delta_iso,
        phys_veto_min_delta_ll_gen=params.phys_veto_min_delta_ll_gen,
        phys_veto_min_delta_bag=params.phys_veto_min_delta_bag,
        phys_veto_min_delta_explained=params.phys_veto_min_delta_explained,
        phys_veto_max_cat_explained=params.phys_veto_max_cat_explained,
        phys_veto_protect_top_k=params.phys_veto_protect_top_k,
        softmax_topk=params.softmax_topk,
    )


def _softmax(scores: np.ndarray, temp: float) -> np.ndarray:
    if len(scores) == 0:
        return np.zeros(0, dtype=np.float64)
    z = (scores - float(np.max(scores))) / max(float(temp), 1e-6)
    e = np.exp(np.clip(z, -60.0, 0.0))
    s = float(e.sum())
    return e / s if s > 0.0 else np.full(len(scores), 1.0 / len(scores), dtype=np.float64)


def _softmax_topk(scores: np.ndarray, temp: float, topk: int) -> np.ndarray:
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    k = int(topk)
    if k <= 0 or n <= k:
        return _softmax(scores, temp)
    p_top = _softmax(scores[:k], temp)
    t = max(float(temp), 1e-6)
    anchor_s = float(scores[k - 1])
    anchor_p = float(p_top[-1])
    tail = scores[k:]
    m = n - k
    z_tail = (tail - anchor_s) / t
    rank_decay = 1.0 - 1e-6 * (np.arange(1, m + 1, dtype=np.float64) / float(m + 1))
    base_tail = anchor_p * np.exp(np.clip(z_tail, -50.0, 0.0))
    p_tail = np.maximum(base_tail, 1e-29) * rank_decay
    p_tail = np.minimum(p_tail, anchor_p * rank_decay)
    out = np.empty(n, dtype=np.float64)
    out[:k] = p_top
    out[k:] = p_tail
    return out


def filter_phys_veto_gen_indices(
    gen_ord: np.ndarray,
    s1: np.ndarray,
    cr: np.ndarray,
    iso: np.ndarray,
    *,
    gen_ll_gen: np.ndarray | None,
    gen_explained: np.ndarray | None,
    ref_cat_iso: float,
    ref_ll_gen: float | None,
    ref_explained_v: float | None,
    cat_top1_bag: float | None,
    has_iso: bool,
    params: BayesianInterleaveParams,
) -> tuple[np.ndarray, bool]:
    need_delta_iso = float(params.phys_veto_min_delta_iso) > -1e8
    need_delta_ll = float(params.phys_veto_min_delta_ll_gen) > -1e8
    need_delta_exp = float(params.phys_veto_min_delta_explained) > -1e8
    need_max_cat_exp = float(params.phys_veto_max_cat_explained) <= 1.0
    need_delta_bag = float(params.phys_veto_min_delta_bag) > -1e8
    any_per_cand = need_delta_iso or need_delta_ll or need_delta_exp or need_delta_bag
    if not (any_per_cand or need_max_cat_exp):
        return gen_ord, False
    if not has_iso and (need_delta_iso or need_delta_ll or need_delta_exp or need_max_cat_exp):
        return gen_ord, True
    if need_max_cat_exp and (
        ref_explained_v is None or ref_explained_v >= float(params.phys_veto_max_cat_explained)
    ):
        return gen_ord, True
    if not any_per_cand:
        return gen_ord, False
    ll_g = np.asarray(gen_ll_gen, dtype=np.float64) if gen_ll_gen is not None else None
    ge_arr = np.asarray(gen_explained, dtype=np.float64) if gen_explained is not None else None
    bag_c = float(cat_top1_bag) if (cat_top1_bag is not None and math.isfinite(float(cat_top1_bag))) else None
    passing: list[int] = []
    for gi in gen_ord.tolist():
        if need_delta_iso:
            if not np.isfinite(iso[gi]) or not np.isfinite(ref_cat_iso):
                continue
            if float(iso[gi] - ref_cat_iso) < float(params.phys_veto_min_delta_iso):
                continue
        if need_delta_ll:
            if ref_ll_gen is None or ll_g is None or gi >= len(ll_g) or not math.isfinite(float(ll_g[gi])):
                continue
            if float(np.clip(float(ll_g[gi]) - ref_ll_gen, -6.0, 6.0)) < float(params.phys_veto_min_delta_ll_gen):
                continue
        if need_delta_exp:
            if ref_explained_v is None or ge_arr is None or gi >= len(ge_arr) or not math.isfinite(float(ge_arr[gi])):
                continue
            if float(np.clip(float(ge_arr[gi]) - ref_explained_v, -1.0, 1.0)) < float(
                params.phys_veto_min_delta_explained
            ):
                continue
        if need_delta_bag:
            bag_g = float(s1[gi] + cr[gi])
            if bag_c is None or not math.isfinite(bag_g):
                continue
            if float(np.clip(bag_g - bag_c, -12.0, 12.0)) < float(params.phys_veto_min_delta_bag):
                continue
        passing.append(gi)
    if passing:
        return np.asarray(passing, dtype=np.int64), False
    return gen_ord, True


def interleave_c3_bayesian_probs(
    cat_keys: list[str],
    cat_scores: np.ndarray,
    cat_iso: np.ndarray,
    gen_keys: list[str],
    gen_s1: np.ndarray,
    gen_cross: np.ndarray,
    gen_iso: np.ndarray,
    gen_an: np.ndarray,
    *,
    gen_pms3: np.ndarray | None = None,
    gen_prior: np.ndarray | None = None,
    gen_writer_logp: np.ndarray | None = None,
    gen_writer_count: np.ndarray | None = None,
    c1_prob: float = 0.0,
    cat_top1_prior: float = 0.0,
    cat_anchor_iso_joint: float | None = None,
    cat_top1_ll_gen: float | None = None,
    gen_ll_gen: np.ndarray | None = None,
    cat_anchor_ll_gen: float | None = None,
    cat_top1_explained: float | None = None,
    cat_top1_bag: float | None = None,
    cat_top1_an: float | None = None,
    gen_r_slate: np.ndarray | None = None,
    gen_r_bilat: np.ndarray | None = None,
    gen_explained: np.ndarray | None = None,
    gen_ll_obs: np.ndarray | None = None,
    cat_anchor_r_slate: float | None = None,
    cat_anchor_r_bilat: float | None = None,
    cat_anchor_explained: float | None = None,
    cat_anchor_ll_obs: float | None = None,
    s2_absent_logit: float | None = None,
    has_iso: bool = True,
    max_inject: int | None = None,
    max_rank: int = 25,
    params: BayesianInterleaveParams = DEFAULT_BAYESIAN_INTERLEAVE,
) -> list[tuple[str, float]]:
    if max_rank <= 0:
        return []
    cat_s = np.asarray(cat_scores, dtype=np.float64)
    cat_i = np.asarray(cat_iso, dtype=np.float64)
    cat_raw_ord = np.argsort(-cat_s, kind="stable") if len(cat_keys) else np.zeros(0, dtype=np.int64)
    cat_dedup: list[int] = []
    seen_ck: set[str] = set()
    for ci in cat_raw_ord.tolist():
        k = cat_keys[ci]
        if k and k not in seen_ck:
            seen_ck.add(k)
            cat_dedup.append(ci)
            if len(cat_dedup) >= max_rank:
                break
    cat_ord = np.asarray(cat_dedup, dtype=np.int64)
    p_cat_only = (
        _softmax_topk(cat_s[cat_ord], params.temp_cat, params.softmax_topk)
        if len(cat_ord)
        else np.zeros(0, dtype=np.float64)
    )
    cat_only = [(cat_keys[int(ci)], float(p_cat_only[pos])) for pos, ci in enumerate(cat_ord.tolist())]
    if not gen_keys or float(c1_prob) >= params.c1_veto or (max_inject is not None and max_inject <= 0):
        return cat_only
    s1 = np.asarray(gen_s1, dtype=np.float64)
    cr = np.asarray(gen_cross, dtype=np.float64)
    iso = np.asarray(gen_iso, dtype=np.float64)
    an = np.asarray(gen_an, dtype=np.float64)
    pm = np.zeros(len(s1), dtype=np.float64) if gen_pms3 is None else np.asarray(gen_pms3, dtype=np.float64)
    pr = np.zeros(len(s1), dtype=np.float64) if gen_prior is None else np.asarray(gen_prior, dtype=np.float64)
    wlp_z = np.zeros(len(s1), dtype=np.float64)
    if gen_writer_logp is not None and params.w_writer_logp_rank != 0.0:
        wlp_raw = np.asarray(gen_writer_logp, dtype=np.float64)
        wlp_ok = np.isfinite(wlp_raw)
        if int(wlp_ok.sum()) >= 2:
            wlp_m = float(np.mean(wlp_raw[wlp_ok]))
            wlp_sd = float(np.std(wlp_raw[wlp_ok]))
            if wlp_sd > 1e-6:
                wlp_z = np.where(wlp_ok, np.clip((wlp_raw - wlp_m) / wlp_sd, -4.0, 4.0), 0.0)
    wc_t = (
        np.log1p(np.maximum(np.asarray(gen_writer_count, dtype=np.float64), 0.0))
        if (gen_writer_count is not None and params.w_writer_count_rank != 0.0)
        else np.zeros(len(s1), dtype=np.float64)
    )
    w_iso_eff = params.w_iso_rank if has_iso else 0.0
    w_an_eff = (
        min(float(params.w_an_rank), float(params.w_an_rank_cap))
        if float(params.w_an_rank_cap) > 0.0
        else float(params.w_an_rank)
    )
    gen_sc = (
        params.w_s1_rank * s1
        + params.w_cross_rank * cr
        + w_iso_eff * iso
        + w_an_eff * an
        + params.w_pms3_rank * pm
        + params.w_prior_rank * pr
        + params.w_writer_logp_rank * wlp_z
        + params.w_writer_count_rank * wc_t
    )
    gen_cap = max_rank if max_inject is None else min(max_rank, int(max_inject))
    gen_raw_ord = np.argsort(-gen_sc, kind="stable")
    gen_dedup: list[int] = []
    seen_gk: set[str] = set()
    for gi in gen_raw_ord.tolist():
        k = gen_keys[gi]
        if k and k not in seen_gk:
            seen_gk.add(k)
            gen_dedup.append(gi)
            if len(gen_dedup) >= gen_cap:
                break
    gen_ord = np.asarray(gen_dedup, dtype=np.int64)
    if len(gen_ord) == 0:
        return cat_only
    if len(cat_ord) == 0:
        p_g_only = _softmax(gen_sc[gen_ord], params.temp_gen)
        return [(gen_keys[int(gi)], float(p_g_only[pos])) for pos, gi in enumerate(gen_ord.tolist())]

    top_c = int(cat_ord[0])
    cat_margin = float(cat_s[top_c] - cat_s[int(cat_ord[1])]) if len(cat_ord) >= 2 else 0.0
    ref_cat_iso = (
        float(cat_anchor_iso_joint)
        if (cat_anchor_iso_joint is not None and np.isfinite(float(cat_anchor_iso_joint)))
        else float(cat_i[top_c])
    )
    ref_ll_gen: float | None = None
    if has_iso:
        if cat_anchor_ll_gen is not None and math.isfinite(float(cat_anchor_ll_gen)):
            ref_ll_gen = float(cat_anchor_ll_gen)
        elif cat_top1_ll_gen is not None and math.isfinite(float(cat_top1_ll_gen)):
            ref_ll_gen = float(cat_top1_ll_gen)
    ref_explained_v: float | None = None
    if has_iso:
        if cat_anchor_explained is not None and math.isfinite(float(cat_anchor_explained)):
            ref_explained_v = float(cat_anchor_explained)
        elif cat_top1_explained is not None and math.isfinite(float(cat_top1_explained)):
            ref_explained_v = float(cat_top1_explained)
    gen_ord, phys_vetoed = filter_phys_veto_gen_indices(
        gen_ord,
        s1,
        cr,
        iso,
        gen_ll_gen=gen_ll_gen,
        gen_explained=gen_explained,
        ref_cat_iso=ref_cat_iso,
        ref_ll_gen=ref_ll_gen,
        ref_explained_v=ref_explained_v,
        cat_top1_bag=cat_top1_bag,
        has_iso=has_iso,
        params=params,
    )
    if phys_vetoed and int(params.phys_veto_protect_top_k) <= 0:
        return cat_only
    top_g = int(gen_ord[0])
    delta_iso = (
        float(iso[top_g] - ref_cat_iso)
        if (has_iso and np.isfinite(iso[top_g]) and np.isfinite(ref_cat_iso))
        else 0.0
    )
    logit = (
        params.bias
        + params.w_delta_iso * delta_iso
        - params.w_c1_prob * float(np.clip(c1_prob, 0.0, 1.0))
        - params.w_cat_margin * float(np.log1p(max(cat_margin, 0.0) * max(float(params.margin_scale), 1e-6)))
        - params.w_cat_prior * max(float(cat_top1_prior), 0.0)
        + params.w_pms3_top1 * float(np.clip(pm[top_g], 0.0, 1.0))
    )
    if has_iso and ref_ll_gen is not None and math.isfinite(ref_ll_gen):
        if params.w_cat_ll_deficit != 0.0:
            ll_deficit = min(max(0.0, float(params.ll_gen_ref) - ref_ll_gen), 6.0)
            logit += float(params.w_cat_ll_deficit) * ll_deficit
        if gen_ll_gen is not None and params.w_delta_ll_gen != 0.0:
            ll_g = np.asarray(gen_ll_gen, dtype=np.float64)
            if top_g < len(ll_g) and math.isfinite(float(ll_g[top_g])):
                delta_ll_gen_v = float(np.clip(float(ll_g[top_g]) - ref_ll_gen, -6.0, 6.0))
                logit += float(params.w_delta_ll_gen) * delta_ll_gen_v
    if has_iso and params.w_cat_explained != 0.0 and ref_explained_v is not None:
        logit -= float(params.w_cat_explained) * float(np.clip(ref_explained_v, 0.0, 1.0))
    if has_iso and ref_explained_v is not None and gen_explained is not None and params.w_delta_explained != 0.0:
        ge_arr = np.asarray(gen_explained, dtype=np.float64)
        if top_g < len(ge_arr) and math.isfinite(float(ge_arr[top_g])):
            delta_explained_v = float(np.clip(float(ge_arr[top_g]) - ref_explained_v, -1.0, 1.0))
            logit += float(params.w_delta_explained) * delta_explained_v
    if has_iso and params.w_delta_r_slate != 0.0 and gen_r_slate is not None and cat_anchor_r_slate is not None:
        rs_arr = np.asarray(gen_r_slate, dtype=np.float64)
        if top_g < len(rs_arr) and math.isfinite(float(rs_arr[top_g])) and math.isfinite(float(cat_anchor_r_slate)):
            logit += float(params.w_delta_r_slate) * float(
                np.clip(float(rs_arr[top_g]) - float(cat_anchor_r_slate), -6.0, 6.0)
            )
    if has_iso and params.w_delta_r_bilat != 0.0 and gen_r_bilat is not None and cat_anchor_r_bilat is not None:
        rb_arr = np.asarray(gen_r_bilat, dtype=np.float64)
        if top_g < len(rb_arr) and math.isfinite(float(rb_arr[top_g])) and math.isfinite(float(cat_anchor_r_bilat)):
            logit += float(params.w_delta_r_bilat) * float(
                np.clip(float(rb_arr[top_g]) - float(cat_anchor_r_bilat), -6.0, 6.0)
            )
    if has_iso and params.w_delta_ll_obs != 0.0 and gen_ll_obs is not None and cat_anchor_ll_obs is not None:
        lo_arr = np.asarray(gen_ll_obs, dtype=np.float64)
        if top_g < len(lo_arr) and math.isfinite(float(lo_arr[top_g])) and math.isfinite(float(cat_anchor_ll_obs)):
            logit += float(params.w_delta_ll_obs) * float(
                np.clip(float(lo_arr[top_g]) - float(cat_anchor_ll_obs), -6.0, 6.0)
            )
    if cat_top1_bag is not None and params.w_delta_bag != 0.0:
        bag_c = float(cat_top1_bag)
        bag_g = float(s1[top_g] + cr[top_g])
        if math.isfinite(bag_c) and math.isfinite(bag_g):
            logit += float(params.w_delta_bag) * float(np.clip(bag_g - bag_c, -12.0, 12.0))
    if params.w_delta_an != 0.0 and cat_top1_an is not None:
        an_c = float(cat_top1_an)
        an_g = float(an[top_g])
        if math.isfinite(an_c) and math.isfinite(an_g):
            delta_an = float(np.clip(an_g - an_c, -2.0, 2.0))
            logit += float(params.w_delta_an) * delta_an
    if params.w_gen_margin != 0.0 and len(gen_ord) >= 2:
        gen_margin = float(gen_sc[top_g] - gen_sc[int(gen_ord[1])])
        if math.isfinite(gen_margin):
            logit += float(params.w_gen_margin) * float(
                np.log1p(max(gen_margin, 0.0) * max(float(params.margin_scale), 1e-6))
            )
    if params.w_s2_absent != 0.0 and s2_absent_logit is not None:
        s2_ab_v = float(s2_absent_logit)
        if math.isfinite(s2_ab_v):
            logit += float(params.w_s2_absent) * float(np.clip(s2_ab_v, -12.0, 12.0))
    pi_c3 = float(np.clip(1.0 / (1.0 + np.exp(-float(np.clip(logit, -30.0, 30.0)))), params.min_pi, params.max_pi))

    p_cat = _softmax_topk(cat_s[cat_ord], params.temp_cat, params.softmax_topk)
    p_gen = _softmax(gen_sc[gen_ord], params.temp_gen)
    cat_key_set = {cat_keys[int(ci)] for ci in cat_ord.tolist()}
    comb: dict[str, float] = {}
    for idx_pos, ci in enumerate(cat_ord.tolist()):
        k = cat_keys[ci]
        comb[k] = comb.get(k, 0.0) + (1.0 - pi_c3) * float(p_cat[idx_pos])
    for idx_pos, gi in enumerate(gen_ord.tolist()):
        k = gen_keys[gi]
        comb[k] = comb.get(k, 0.0) + pi_c3 * float(p_gen[idx_pos])
    ranked = sorted(comb.items(), key=lambda kv: (-kv[1], kv[0]))
    if phys_vetoed and int(params.phys_veto_protect_top_k) > 0:
        prot_k = min(int(params.phys_veto_protect_top_k), len(cat_ord))
        prot_keys = [cat_keys[int(ci)] for ci in cat_ord[:prot_k].tolist()]
        prot_set = set(prot_keys)
        prot_head = [(k, float(comb[k])) for k in prot_keys]
        min_prot_p = min((p for _, p in prot_head), default=0.0)
        tail_cat = [(k, float(p)) for k, p in ranked if k in cat_key_set and k not in prot_set]
        tail_c3 = [(k, float(p)) for k, p in ranked if k not in cat_key_set]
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
    if max_inject is None:
        return ranked[:max_rank]
    out: list[tuple[str, float]] = []
    n_inj = 0
    for k, p in ranked:
        if len(out) >= max_rank:
            break
        if k not in cat_key_set:
            if n_inj >= max_inject:
                continue
            n_inj += 1
        out.append((k, p))
    return out


def interleave_c3_bayesian(
    cat_keys: list[str],
    cat_scores: np.ndarray,
    cat_iso: np.ndarray,
    gen_keys: list[str],
    gen_s1: np.ndarray,
    gen_cross: np.ndarray,
    gen_iso: np.ndarray,
    gen_an: np.ndarray,
    *,
    gen_pms3: np.ndarray | None = None,
    gen_prior: np.ndarray | None = None,
    gen_writer_logp: np.ndarray | None = None,
    gen_writer_count: np.ndarray | None = None,
    c1_prob: float = 0.0,
    cat_top1_prior: float = 0.0,
    cat_anchor_iso_joint: float | None = None,
    cat_top1_ll_gen: float | None = None,
    gen_ll_gen: np.ndarray | None = None,
    cat_anchor_ll_gen: float | None = None,
    cat_top1_explained: float | None = None,
    cat_top1_bag: float | None = None,
    cat_top1_an: float | None = None,
    gen_r_slate: np.ndarray | None = None,
    gen_r_bilat: np.ndarray | None = None,
    gen_explained: np.ndarray | None = None,
    gen_ll_obs: np.ndarray | None = None,
    cat_anchor_r_slate: float | None = None,
    cat_anchor_r_bilat: float | None = None,
    cat_anchor_explained: float | None = None,
    cat_anchor_ll_obs: float | None = None,
    s2_absent_logit: float | None = None,
    has_iso: bool = True,
    max_inject: int | None = None,
    max_rank: int = 25,
    params: BayesianInterleaveParams = DEFAULT_BAYESIAN_INTERLEAVE,
) -> list[str]:
    return [
        k
        for k, _ in interleave_c3_bayesian_probs(
            cat_keys,
            cat_scores,
            cat_iso,
            gen_keys,
            gen_s1,
            gen_cross,
            gen_iso,
            gen_an,
            gen_pms3=gen_pms3,
            gen_prior=gen_prior,
            gen_writer_logp=gen_writer_logp,
            gen_writer_count=gen_writer_count,
            c1_prob=c1_prob,
            cat_top1_prior=cat_top1_prior,
            cat_anchor_iso_joint=cat_anchor_iso_joint,
            cat_top1_ll_gen=cat_top1_ll_gen,
            gen_ll_gen=gen_ll_gen,
            cat_anchor_ll_gen=cat_anchor_ll_gen,
            cat_top1_explained=cat_top1_explained,
            cat_top1_bag=cat_top1_bag,
            cat_top1_an=cat_top1_an,
            gen_r_slate=gen_r_slate,
            gen_r_bilat=gen_r_bilat,
            gen_explained=gen_explained,
            gen_ll_obs=gen_ll_obs,
            cat_anchor_r_slate=cat_anchor_r_slate,
            cat_anchor_r_bilat=cat_anchor_r_bilat,
            cat_anchor_explained=cat_anchor_explained,
            cat_anchor_ll_obs=cat_anchor_ll_obs,
            s2_absent_logit=s2_absent_logit,
            has_iso=has_iso,
            max_inject=max_inject,
            max_rank=max_rank,
            params=params,
        )
    ]


C3_TRIGGER_SCHEMA = "c3_trigger_gate_v1"
C3_TRIGGER_FEATURES: tuple[str, ...] = (
    "c1_prob",
    "ll_gen",
    "ll_miss",
    "prior",
    "s1",
    "cross",
    "explained",
    "r_bilat",
    "r_slate",
    "margin",
    "log_n_cands",
    "s2_absent_logit",
)


@dataclass(frozen=True)
class C3TriggerGate:
    bias: float
    weights: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    features: tuple[str, ...] = C3_TRIGGER_FEATURES
    threshold: float = 0.12
    schema: str = C3_TRIGGER_SCHEMA

    def predict_prob(self, feats: dict[str, float | None]) -> float:
        z = float(self.bias)
        for name, w, mu, sd in zip(self.features, self.weights, self.means, self.stds, strict=True):
            raw = feats.get(name)
            if raw is None:
                continue
            val = float(raw)
            if not math.isfinite(val):
                continue
            s = float(sd) if (math.isfinite(float(sd)) and float(sd) > 1e-6) else 1.0
            z += float(w) * ((val - float(mu)) / s)
        z = max(-40.0, min(40.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "features": list(self.features),
            "bias": float(self.bias),
            "weights": [float(x) for x in self.weights],
            "means": [float(x) for x in self.means],
            "stds": [float(x) for x in self.stds],
            "threshold": float(self.threshold),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> C3TriggerGate:
        feats = tuple(str(x) for x in (raw.get("features") or C3_TRIGGER_FEATURES))
        w = tuple(float(x) for x in (raw.get("weights") or ()))
        m = tuple(float(x) for x in (raw.get("means") or ()))
        s = tuple(float(x) for x in (raw.get("stds") or ()))
        if not (len(feats) == len(w) == len(m) == len(s) and len(feats) > 0):
            raise ValueError("C3TriggerGate features/weights/means/stds length mismatch")
        return cls(
            bias=float(raw["bias"]),
            weights=w,
            means=m,
            stds=s,
            features=feats,
            threshold=float(raw.get("threshold", 0.12)),
            schema=str(raw.get("schema", C3_TRIGGER_SCHEMA)),
        )


def load_c3_trigger_gate(path: Path | str) -> C3TriggerGate:
    return C3TriggerGate.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_c3_trigger_gate(gate: C3TriggerGate, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(gate.to_dict(), indent=2) + "\n", encoding="utf-8")


def fit_c3_trigger_gate(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    *,
    features: tuple[str, ...] = C3_TRIGGER_FEATURES,
    C: float = 0.3,
    target_recall: float = 0.95,
    n_splits: int = 5,
) -> tuple[C3TriggerGate, dict[str, float]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    x_raw = np.asarray(X, dtype=np.float64)
    y_bin = (np.asarray(y) > 0).astype(np.int64)
    cl = np.asarray(clusters)
    if x_raw.ndim != 2 or x_raw.shape[1] != len(features):
        raise ValueError(f"expected X shape (N, {len(features)}), got {x_raw.shape}")
    fin = np.isfinite(x_raw)
    means = np.zeros(len(features), dtype=np.float64)
    stds = np.ones(len(features), dtype=np.float64)
    x_imp = np.zeros_like(x_raw)
    for j in range(len(features)):
        ok = fin[:, j]
        if ok.any():
            mu = float(np.mean(x_raw[ok, j]))
            sd = float(np.std(x_raw[ok, j]))
            means[j] = mu
            stds[j] = sd if sd > 1e-6 else 1.0
            x_imp[:, j] = np.where(ok, (x_raw[:, j] - mu) / stds[j], 0.0)

    oof = np.zeros(len(y_bin), dtype=np.float64)
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    eff_splits = min(int(n_splits), max(2, len(np.unique(cl))), max(2, min(n_pos, n_neg)))
    sgkf = StratifiedGroupKFold(n_splits=eff_splits)
    for tr, va in sgkf.split(x_imp, y_bin, cl):
        clf_cv = LogisticRegression(C=float(C), max_iter=1000).fit(x_imp[tr], y_bin[tr])
        oof[va] = clf_cv.predict_proba(x_imp[va])[:, 1]
    oof_auc = float(roc_auc_score(y_bin, oof))
    thr = float(np.quantile(oof[y_bin == 1], max(0.0, min(1.0, 1.0 - float(target_recall)))))
    c3_rec = float((oof[y_bin == 1] >= thr).mean())
    neg_pass = float((oof[y_bin == 0] >= thr).mean())

    clf = LogisticRegression(C=float(C), max_iter=1000).fit(x_imp, y_bin)
    gate = C3TriggerGate(
        bias=float(clf.intercept_[0]),
        weights=tuple(float(v) for v in clf.coef_[0].tolist()),
        means=tuple(float(v) for v in means.tolist()),
        stds=tuple(float(v) for v in stds.tolist()),
        features=features,
        threshold=thr,
    )
    metrics = {
        "oof_auroc": round(oof_auc, 5),
        "threshold": round(thr, 5),
        "oof_c3_recall": round(c3_rec, 5),
        "oof_neg_pass": round(neg_pass, 5),
    }
    return gate, metrics
