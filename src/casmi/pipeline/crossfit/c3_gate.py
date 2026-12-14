from __future__ import annotations

import math
from dataclasses import dataclass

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
    gen_sc = (
        params.w_s1_rank * s1
        + params.w_cross_rank * cr
        + w_iso_eff * iso
        + params.w_an_rank * an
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
    top_g = int(gen_ord[0])
    cat_margin = float(cat_s[top_c] - cat_s[int(cat_ord[1])]) if len(cat_ord) >= 2 else 0.0
    ref_cat_iso = (
        float(cat_anchor_iso_joint)
        if (cat_anchor_iso_joint is not None and np.isfinite(float(cat_anchor_iso_joint)))
        else float(cat_i[top_c])
    )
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
    ref_ll_gen: float | None = None
    if has_iso:
        if cat_anchor_ll_gen is not None and math.isfinite(float(cat_anchor_ll_gen)):
            ref_ll_gen = float(cat_anchor_ll_gen)
        elif cat_top1_ll_gen is not None and math.isfinite(float(cat_top1_ll_gen)):
            ref_ll_gen = float(cat_top1_ll_gen)
    if has_iso and ref_ll_gen is not None and math.isfinite(ref_ll_gen):
        if params.w_cat_ll_deficit != 0.0:
            ll_deficit = min(max(0.0, float(params.ll_gen_ref) - ref_ll_gen), 6.0)
            logit += float(params.w_cat_ll_deficit) * ll_deficit
        if params.w_delta_ll_gen != 0.0 and gen_ll_gen is not None:
            ll_g = np.asarray(gen_ll_gen, dtype=np.float64)
            if top_g < len(ll_g) and math.isfinite(float(ll_g[top_g])):
                delta_ll_gen = float(np.clip(float(ll_g[top_g]) - ref_ll_gen, -6.0, 6.0))
                logit += float(params.w_delta_ll_gen) * delta_ll_gen
    if has_iso and params.w_cat_explained != 0.0 and cat_top1_explained is not None:
        exp_v = float(cat_top1_explained)
        if math.isfinite(exp_v):
            logit -= float(params.w_cat_explained) * float(np.clip(exp_v, 0.0, 1.0))
    if params.w_delta_bag != 0.0 and cat_top1_bag is not None:
        bag_c = float(cat_top1_bag)
        bag_g = float(s1[top_g] + cr[top_g])
        if math.isfinite(bag_c) and math.isfinite(bag_g):
            delta_bag = float(np.clip(bag_g - bag_c, -12.0, 12.0))
            logit += float(params.w_delta_bag) * delta_bag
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
            has_iso=has_iso,
            max_inject=max_inject,
            max_rank=max_rank,
            params=params,
        )
    ]
