from __future__ import annotations

from typing import NamedTuple

import torch

from casmi.models.omni import objective
from casmi.models.omni.contracts import Scores, Units


class IsoLossOut(NamedTuple):
    total: torch.Tensor
    ce: torch.Tensor
    qce: torch.Tensor
    gauge: torch.Tensor
    gauge_spread: torch.Tensor
    raw_ce: torch.Tensor
    units: torch.Tensor
    top1: torch.Tensor
    raw_top1: torch.Tensor
    hard_ce: torch.Tensor | None = None
    r_only_ce: torch.Tensor | None = None
    truth_gauge: torch.Tensor | None = None


def offdiag_gauge(r: torch.Tensor, u: Units) -> dict[str, torch.Tensor]:
    U, K, C = r.shape
    cols = u.live.any(1)
    pos = torch.arange(C, device=r.device)[None, None, :]
    is_truth = u.member[:, :, None] & (pos == u.truth[:, :, None])
    off = u.live & ~is_truth
    n_off = off.sum(1).to(r.dtype)
    has_off = cols & (n_off > 0)
    m_off = torch.where(has_off, torch.where(off, r, 0.0).sum(1) / n_off.clamp(min=1.0), 0.0)
    k = u.k.to(r.dtype)
    col_w = torch.where(has_off, n_off / k.clamp(min=1.0)[:, None], 0.0)
    w_sum = col_w.sum(-1).clamp(min=1e-12)
    sq = (col_w * m_off * m_off).sum(-1) / w_sum

    md = m_off.detach()
    mu = (col_w * md).sum(-1, keepdim=True) / w_sum[:, None]
    var = (col_w * (md - mu) ** 2).sum(-1) / w_sum
    two = u.k >= 2
    is_truth_col = is_truth.any(1)
    t_has_off = is_truth_col & has_off
    t_cnt = t_has_off.sum(-1).to(r.dtype).clamp(min=1.0)
    t_sq = torch.where(t_has_off, m_off * m_off, 0.0).sum(-1) / t_cnt
    return {
        "gauge": torch.where(two, k * sq, 0.0).sum(),
        "gauge_spread": torch.where(two, k * var, 0.0).sum(),
        "truth_gauge": torch.where(two & t_has_off.any(-1), k * t_sq, 0.0).sum(),
    }


def isoformer_loss(
    ll_weighted: torch.Tensor,
    w_eff: torch.Tensor,
    r_iso: torch.Tensor,
    u: Units,
    *,
    qce_weight: float = 1.0,
    gauge_weight: float = 0.05,
    truth_gauge_weight: float = 0.0,
    hard_cols: torch.Tensor | None = None,
    hard_aux_weight: float = 0.0,
    r_only_weight: float = 0.0,
    single_query: bool = False,
) -> IsoLossOut:
    sc = Scores(ll_weighted.float(), w_eff.float(), r_iso.float())
    if single_query:
        if sc.ll.shape[1] != 1:
            raise ValueError("single-query list loss expects one acquisition bag per unit")
        return _single_query_loss(sc.raw, sc.r, u, hard_cols, hard_aux_weight, r_only_weight)
    m = objective.matching(sc, u)
    og = offdiag_gauge(r_iso.float(), u)
    denom = m["units"].clamp(min=1).float()
    ce = m["ce"] / denom
    qce = m["qce"] / denom
    gauge = og["gauge"] / denom
    gauge_spread = og["gauge_spread"] / denom
    raw_ce = m["raw_ce"] / denom
    hard_ce = None
    r_only_ce = None
    total = ce + qce_weight * qce + gauge_weight * gauge
    truth_gauge = og["truth_gauge"] / denom
    if truth_gauge_weight > 0.0:
        total = total + truth_gauge_weight * truth_gauge
    if hard_cols is not None and hard_aux_weight > 0.0:
        U, K, C = u.live.shape
        pos = torch.arange(C, device=u.live.device)[None, None, :]
        any_truth = (u.member[:, :, None] & (pos == u.truth[:, :, None])).any(dim=1)
        cols_h = (hard_cols.bool() | any_truth) & u.live.any(dim=1)
        u_hard = u._replace(live=u.live & cols_h[:, None, :])
        mh = objective.matching(sc, u_hard)
        hard_ce = mh["ce"] / denom
        total = total + hard_aux_weight * hard_ce
    if r_only_weight > 0.0:
        sc_r = Scores(torch.zeros_like(sc.ll), torch.ones_like(sc.w), sc.r)
        mr = objective.matching(sc_r, u)
        r_only_ce = mr["ce"] / denom
        r_only_qce = mr["qce"] / denom
        total = total + r_only_weight * (r_only_ce + qce_weight * r_only_qce)
    return IsoLossOut(
        total=total,
        ce=ce,
        qce=qce,
        gauge=gauge,
        gauge_spread=gauge_spread,
        raw_ce=raw_ce,
        units=m["units"],
        top1=m["top1"],
        raw_top1=m["raw_top1"],
        hard_ce=hard_ce,
        r_only_ce=r_only_ce,
        truth_gauge=truth_gauge,
    )


def contrastive_s2_loss(
    s_con: torch.Tensor,
    tau_c: torch.Tensor,
    u: Units,
    *,
    qce_weight: float = 1.0,
    gauge_weight: float = 0.05,
    truth_gauge_weight: float = 0.0,
) -> torch.Tensor:
    s_scaled = s_con * tau_c
    lo = isoformer_loss(
        torch.zeros_like(s_scaled), torch.ones_like(s_scaled), s_scaled, u,
        qce_weight=qce_weight, gauge_weight=0.0, truth_gauge_weight=0.0,
    )
    if gauge_weight <= 0.0 and truth_gauge_weight <= 0.0:
        return lo.total
    og = offdiag_gauge((s_con * tau_c.detach()).float(), u)
    denom = lo.units.clamp(min=1).float()
    return lo.total + (gauge_weight * og["gauge"] + truth_gauge_weight * og["truth_gauge"]) / denom


def _single_query_loss(
    scores: torch.Tensor,
    r_iso: torch.Tensor,
    u: Units,
    hard_cols: torch.Tensor | None,
    hard_weight: float,
    r_only_weight: float = 0.0,
) -> IsoLossOut:
    main = objective.list_ce(scores, u)
    n = main["units"].clamp(min=1)
    ce = main["ce"] / n
    hard_ce = None
    r_only_ce = None
    total = ce
    if hard_cols is not None and hard_weight > 0:
        columns = torch.arange(scores.shape[-1], device=scores.device)
        keep = hard_cols[:, None, :] | (columns == u.truth[..., None])
        hard = u._replace(live=u.live & keep)
        hard_ce = objective.list_ce(scores, hard)["ce"] / n
        total = total + hard_weight * hard_ce
    if r_only_weight > 0.0:
        r_only_ce = objective.list_ce(r_iso, u)["ce"] / n
        total = total + r_only_weight * r_only_ce
    zero = ce.new_zeros(())
    return IsoLossOut(total, ce, zero, zero, zero, ce.detach(), main["units"], main["top1"], main["top1"], hard_ce, r_only_ce)


class Stage3LossOut(NamedTuple):
    total: torch.Tensor
    bag_ce: torch.Tensor
    absent_bce: torch.Tensor
    rank_ce: torch.Tensor
    top1_present: torch.Tensor
    absent_acc: torch.Tensor
    p_absent_pos_mean: torch.Tensor
    p_absent_neg_mean: torch.Tensor
    n_bags: torch.Tensor
    n_present: torch.Tensor
    n_absent: torch.Tensor
    r_only_rank_ce: torch.Tensor | None = None


def stage3_bag_loss(
    score: torch.Tensor,
    z_absent: torch.Tensor,
    cand_valid: torch.Tensor,
    truth_idx: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    *,
    absent_bce_weight: float = 0.5,
    r_iso: torch.Tensor | None = None,
    r_only_weight: float = 0.0,
    ll_weighted: torch.Tensor | None = None,
    ll_att_weight: float = 0.0,
    ll_att_scale: float = 0.30,
    s3_gauge_weight: float = 0.0,
) -> Stage3LossOut:
    sf = score.float()
    zf = z_absent.float()
    K = sf.shape[1]
    s_mask = sf.masked_fill(~cand_valid, -1e9)
    logits = torch.cat([s_mask, zf[:, None]], dim=-1)

    act = active.bool() & cand_valid.any(dim=-1)
    has_t = act & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < K)
    is_abs = act & (~bag_has_truth.bool())
    tgt = torch.where(has_t, truth_idx.clamp(0, K - 1), torch.full_like(truth_idx, K))

    ce_per = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    n_bags = act.float().sum()
    denom = n_bags.clamp(min=1.0)
    bag_ce = (ce_per * act.float()).sum() / denom

    lse_all = torch.logsumexp(s_mask, dim=-1)
    logit_abs = zf - lse_all
    y_abs = is_abs.float()
    bce_per = torch.nn.functional.binary_cross_entropy_with_logits(logit_abs, y_abs, reduction="none")
    absent_bce = (bce_per * act.float()).sum() / denom

    n_pres = has_t.float().sum()
    n_abs = is_abs.float().sum()
    r_only_rank_ce = None
    ll_att_rank_ce = None
    if has_t.any():
        rank_ce_per = torch.nn.functional.cross_entropy(s_mask, truth_idx.clamp(0, K - 1), reduction="none")
        rank_ce = (rank_ce_per * has_t.float()).sum() / n_pres.clamp(min=1.0)
        pred_top1 = s_mask.argmax(dim=-1)
        top1_pres = ((pred_top1 == truth_idx) & has_t).float().sum() / n_pres.clamp(min=1.0)
        if r_iso is not None and r_only_weight > 0.0:
            r_mask = r_iso.float().masked_fill(~cand_valid, -1e9)
            r_ce_per = torch.nn.functional.cross_entropy(r_mask, truth_idx.clamp(0, K - 1), reduction="none")
            r_only_rank_ce = (r_ce_per * has_t.float()).sum() / n_pres.clamp(min=1.0)
        if ll_weighted is not None and r_iso is not None and ll_att_weight > 0.0:
            att_logits = (ll_att_scale * ll_weighted.detach().float() + r_iso.float()).masked_fill(~cand_valid, -1e9)
            att_ce_per = torch.nn.functional.cross_entropy(att_logits, truth_idx.clamp(0, K - 1), reduction="none")
            ll_att_rank_ce = (att_ce_per * has_t.float()).sum() / n_pres.clamp(min=1.0)
    else:
        rank_ce = sf.new_zeros(())
        top1_pres = sf.new_zeros(())
        if r_iso is not None and r_only_weight > 0.0:
            r_only_rank_ce = sf.new_zeros(())
        if ll_weighted is not None and r_iso is not None and ll_att_weight > 0.0:
            ll_att_rank_ce = sf.new_zeros(())

    with torch.no_grad():
        p_abs = torch.sigmoid(logit_abs)
        pred_abs = p_abs >= 0.5
        absent_acc = ((pred_abs == is_abs) & act).float().sum() / denom
        p_abs_pos = (p_abs * is_abs.float()).sum() / n_abs.clamp(min=1.0)
        p_abs_neg = (p_abs * has_t.float()).sum() / n_pres.clamp(min=1.0)

    total = bag_ce + absent_bce_weight * absent_bce
    if r_only_rank_ce is not None and r_only_weight > 0.0:
        total = total + r_only_weight * r_only_rank_ce
    if ll_att_rank_ce is not None and ll_att_weight > 0.0:
        total = total + ll_att_weight * ll_att_rank_ce
    if r_iso is not None and s3_gauge_weight > 0.0:
        rf = r_iso.float()
        pos = torch.arange(K, device=sf.device)[None, :]
        is_truth_cell = has_t[:, None] & (pos == truth_idx.clamp(0, K - 1)[:, None])
        off_mask = act[:, None] & cand_valid & (~is_truth_cell)
        off_cnt = off_mask.float().sum(dim=-1)
        has_off = off_cnt > 0
        bag_sq = torch.where(off_mask, rf * rf, 0.0).sum(dim=-1) / off_cnt.clamp(min=1.0)
        s3_gauge = torch.where(has_off, bag_sq, 0.0).sum() / has_off.float().sum().clamp(min=1.0)
        total = total + s3_gauge_weight * s3_gauge
    return Stage3LossOut(
        total=total,
        bag_ce=bag_ce,
        absent_bce=absent_bce,
        rank_ce=rank_ce,
        top1_present=top1_pres,
        absent_acc=absent_acc,
        p_absent_pos_mean=p_abs_pos,
        p_absent_neg_mean=p_abs_neg,
        n_bags=n_bags,
        n_present=n_pres,
        n_absent=n_abs,
        r_only_rank_ce=r_only_rank_ce,
    )


def library_aux_loss(
    s_analog: torch.Tensor | None,
    s_exact: torch.Tensor | None,
    has_analog: torch.Tensor | None,
    has_exact: torch.Tensor | None,
    cand_valid: torch.Tensor,
    truth_idx: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    *,
    tau_analog: torch.Tensor | float = 1.0,
    tau_exact: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    if s_analog is None or s_exact is None or has_analog is None or has_exact is None:
        return cand_valid.new_zeros((), dtype=torch.float32)
    K = s_analog.shape[1]
    act = active.bool() & cand_valid.any(dim=-1)
    has_t = act & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < K)
    tgt = truth_idx.clamp(0, K - 1)
    total = s_analog.new_zeros((), dtype=torch.float32)

    m_a = has_t & has_analog.bool()
    if m_a.any():
        logits_a = (s_analog.float() * tau_analog).masked_fill(~cand_valid, -1e9)
        ce_a = torch.nn.functional.cross_entropy(logits_a, tgt, reduction="none")
        total = total + (ce_a * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)

    m_e = has_t & has_exact.bool()
    if m_e.any():
        logits_e = ((s_analog.detach().float() + s_exact.float()) * tau_exact).masked_fill(~cand_valid, -1e9)
        ce_e = torch.nn.functional.cross_entropy(logits_e, tgt, reduction="none")
        total = total + (ce_e * m_e.float()).sum() / m_e.float().sum().clamp(min=1.0)
    return total


def intensity_aux_loss(
    s_int: torch.Tensor | None,
    cand_valid: torch.Tensor,
    truth_idx: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    *,
    tau_int: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    if s_int is None:
        return cand_valid.new_zeros((), dtype=torch.float32)
    K = s_int.shape[1]
    act = active.bool() & cand_valid.any(dim=-1)
    has_t = act & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < K)
    if not has_t.any():
        return s_int.new_zeros((), dtype=torch.float32)
    tgt = truth_idx.clamp(0, K - 1)
    logits = (s_int.float() * tau_int).masked_fill(~cand_valid, -1e9)
    ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    return (ce * has_t.float()).sum() / has_t.float().sum().clamp(min=1.0)


def s3_con_perm_gauge_loss(
    s_con_perm: torch.Tensor | None,
    tau_c: torch.Tensor | float,
    cand_mol: torch.Tensor,
    cand_valid: torch.Tensor,
    truth_idx: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    *,
    truth_mult: float = 1.5,
) -> torch.Tensor:
    if s_con_perm is None:
        return cand_valid.new_zeros((), dtype=torch.float32)
    B_q, K = s_con_perm.shape
    act = active.bool() & cand_valid.any(dim=-1)
    if int(act.sum().item()) < 2:
        return s_con_perm.new_zeros((), dtype=torch.float32)
    dev = s_con_perm.device
    has_t = act & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < K)
    tgt = truth_idx.clamp(0, K - 1)
    b_idx = torch.arange(B_q, device=dev)
    t_mol = torch.where(has_t, cand_mol[b_idx, tgt], torch.full((B_q,), -1, device=dev, dtype=cand_mol.dtype))
    other_bag = b_idx[:, None, None] != b_idx[None, None, :]
    matches_other_truth = (cand_mol[:, :, None] == t_mol[None, None, :]) & has_t[None, None, :] & other_bag
    safe_perm = act[:, None] & cand_valid & (~matches_other_truth.any(dim=-1))

    tau_det = tau_c.detach().float() if isinstance(tau_c, torch.Tensor) else float(tau_c)
    scaled_sq = (s_con_perm.float() * tau_det).square()
    cnt = safe_perm.float().sum(dim=-1)
    has_safe = cnt > 0
    bag_sq = torch.where(safe_perm, scaled_sq, 0.0).sum(dim=-1) / cnt.clamp(min=1.0)
    all_loss = torch.where(has_safe, bag_sq, 0.0).sum() / has_safe.float().sum().clamp(min=1.0)

    truth_safe = has_t & safe_perm[b_idx, tgt]
    truth_sq = torch.where(truth_safe, scaled_sq[b_idx, tgt], 0.0)
    truth_loss = truth_sq.sum() / truth_safe.float().sum().clamp(min=1.0)
    return all_loss + truth_mult * truth_loss


def s3_r_iso_perm_loss(
    r_iso_right: torch.Tensor,
    r_iso_perm: torch.Tensor | None,
    perm_cols: torch.Tensor | None,
    cand_mol: torch.Tensor,
    cand_valid: torch.Tensor,
    truth_idx: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    *,
    var_weight: float = 1.0,
    truth_contrast_weight: float = 1.0,
    cov_weight: float = 0.5,
    p_sd_floor: float = 0.05,
    z_clip: float = 0.0,
) -> torch.Tensor:
    if r_iso_perm is None or perm_cols is None:
        return cand_valid.new_zeros((), dtype=torch.float32)
    B_q, K = cand_valid.shape
    act = active.bool() & cand_valid.any(dim=-1)
    if int(act.sum().item()) < 2:
        return r_iso_perm.new_zeros((), dtype=torch.float32)
    dev = r_iso_perm.device
    has_t = act & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < K)
    tgt = truth_idx.clamp(0, K - 1)

    r_r = r_iso_right.detach().float().gather(1, perm_cols)
    r_p = r_iso_perm.float()
    cv_p = cand_valid.gather(1, perm_cols)
    cm_p = cand_mol.gather(1, perm_cols)

    b_idx = torch.arange(B_q, device=dev)
    t_mol = torch.where(has_t, cand_mol[b_idx, tgt], torch.full((B_q,), -1, device=dev, dtype=cand_mol.dtype))
    other_bag = b_idx[:, None, None] != b_idx[None, None, :]
    matches_other_truth = (cm_p[:, :, None] == t_mol[None, None, :]) & has_t[None, None, :] & other_bag
    safe = act[:, None] & cv_p & (~matches_other_truth.any(dim=-1))

    cnt = safe.float().sum(dim=-1, keepdim=True)
    has_two = (cnt.squeeze(-1) >= 2.0)
    cnt_c = cnt.clamp(min=1.0)
    r_mean = torch.where(safe, r_r, 0.0).sum(dim=-1, keepdim=True) / cnt_c
    r_var = (torch.where(safe, (r_r - r_mean).square(), 0.0).sum(dim=-1, keepdim=True) / cnt_c).clamp(min=0.0)
    row_scale = torch.sqrt(r_var + 1e-6).detach().clamp(min=0.35)

    p_mean = torch.where(safe, r_p, 0.0).sum(dim=-1, keepdim=True) / cnt_c
    p_var = (torch.where(safe, (r_p - p_mean).square(), 0.0).sum(dim=-1, keepdim=True) / cnt_c).clamp(min=0.0)
    p_sd = torch.sqrt(p_var + 1e-8).detach().clamp(min=float(p_sd_floor))

    dev_sq = torch.where(safe, ((r_p - p_mean) / row_scale).square(), 0.0).sum(dim=-1) / cnt_c.squeeze(-1)
    off_sq = torch.where(safe, (r_p / row_scale).square(), 0.0).sum(dim=-1) / cnt_c.squeeze(-1)
    has_any = cnt.squeeze(-1) > 0
    l_var = torch.where(has_any, dev_sq + 0.25 * off_sq, 0.0).sum() / has_any.float().sum().clamp(min=1.0)

    is_t_p = has_t[:, None] & (perm_cols == tgt[:, None]) & safe
    is_d_p = safe & (~is_t_p)
    d_cnt = is_d_p.float().sum(dim=-1)
    has_td = is_t_p.any(dim=-1) & (d_cnt >= 1.0)
    t_val = torch.where(is_t_p, r_p, 0.0).sum(dim=-1) / is_t_p.float().sum(dim=-1).clamp(min=1.0)
    d_mean = torch.where(is_d_p, r_p, 0.0).sum(dim=-1) / d_cnt.clamp(min=1.0)
    z_t = (t_val - d_mean) / p_sd.squeeze(-1)
    if z_clip > 0.0:
        z_t = float(z_clip) * torch.tanh(z_t / float(z_clip))
    l_truth = torch.where(has_td, z_t.square(), 0.0).sum() / has_td.float().sum().clamp(min=1.0)

    r_z = torch.where(safe, (r_r - r_mean) / row_scale, 0.0)
    p_z = torch.where(safe, (r_p - p_mean) / p_sd, 0.0)
    corr = (r_z * p_z).sum(dim=-1) / cnt_c.squeeze(-1)
    l_cov = torch.where(has_two, corr.square(), 0.0).sum() / has_two.float().sum().clamp(min=1.0)

    return var_weight * l_var + truth_contrast_weight * l_truth + cov_weight * l_cov
