from __future__ import annotations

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
