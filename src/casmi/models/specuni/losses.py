"""Unified training losses, dual SwapGuard regularization, L2-SP anchor, and LR parameter groups for SpecUni v1."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.specuni.model import SpecUni, SpecUniOut


class SpecUniLossOut(NamedTuple):
    total: torch.Tensor
    l_list: torch.Tensor
    l_absent: torch.Tensor
    l_bilat_gen: torch.Tensor
    l_rcross_perm: torch.Tensor
    l_duel_null: torch.Tensor
    l_duel_gate: torch.Tensor
    l_rel: torch.Tensor
    l_l2sp: torch.Tensor
    l_ce_aux: torch.Tensor | None = None
    l_recip: torch.Tensor | None = None
    l_fwd_perm: torch.Tensor | None = None
    l_shuf_batch_var: torch.Tensor | None = None


def listwise_present_loss(
    score: torch.Tensor,  # (B_q, C)
    truth_idx: torch.Tensor,  # (B_q,) int64 (-1 if absent)
    cand_valid: torch.Tensor,  # (B_q, C) bool
    bag_has_truth: torch.Tensor,  # (B_q,) bool
    active: torch.Tensor,  # (B_q,) bool
) -> torch.Tensor:
    """Conditional listwise NLL over present bags with >= 2 valid candidates."""
    B_q, C = score.shape
    has_t = active.bool() & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < C) & (cand_valid.sum(dim=-1) >= 2)
    tgt = truth_idx.clamp(0, C - 1)
    masked = score.float().masked_fill(~cand_valid, -1e9)
    ce = F.cross_entropy(masked, tgt, reduction="none")
    return (ce * has_t.float()).sum() / has_t.float().sum().clamp(min=1.0)


def reciprocal_isomer_loss(
    score: torch.Tensor,  # (B_q, C)
    truth_idx: torch.Tensor,  # (B_q,) int64
    partner_idx: torch.Tensor | None,  # (B_q,) int64 (-1 if not reciprocal)
    mate_bag: torch.Tensor | None,  # (B_q,) int64 (-1 if not reciprocal)
    cand_valid: torch.Tensor,  # (B_q, C) bool
    bag_has_truth: torch.Tensor,  # (B_q,) bool
    active: torch.Tensor,  # (B_q,) bool
) -> torch.Tensor:
    """Reciprocal measured-isomer loss on `(A, B)` under `(S_A, S_B)`.

    Combines:
      1. Symmetric directional logistic loss `l_dir = 0.5 * (softplus(-d_A) + softplus(-d_B))` where
         `d_A = s(S_A, A) - s(S_A, B)` and `d_B = s(S_B, B) - s(S_B, A)`, which penalizes per-spectrum
         mistakes (invariant to scan offsets `c(S)` but NOT invariant to additive molecular priors `b(A) - b(B)`;
         for equal margins it is minimized at `b(A) == b(B)`).
      2. Crossed double-difference loss `l_cross = softplus(-0.5 * (d_A + d_B))` — ONLY this crossed term
         is strictly algebraically invariant to any static additive molecular prior `b(mol)` and scan offset `c(S)`.
    """
    if partner_idx is None or mate_bag is None:
        return score.new_zeros((), dtype=torch.float32)
    B_q, C = score.shape
    dev = score.device
    ar = torch.arange(B_q, device=dev)
    m = mate_bag.long()
    in_range = (m >= 0) & (m < B_q) & (ar < m)
    m_safe = m.clamp(0, max(0, B_q - 1))

    t_a = truth_idx.long()
    p_a = partner_idx.long()
    t_b = truth_idx.long()[m_safe]
    p_b = partner_idx.long()[m_safe]

    ta_ok = (t_a >= 0) & (t_a < C)
    pa_ok = (p_a >= 0) & (p_a < C) & (p_a != t_a)
    tb_ok = (t_b >= 0) & (t_b < C)
    pb_ok = (p_b >= 0) & (p_b < C) & (p_b != t_b)

    ta_s = t_a.clamp(0, C - 1)
    pa_s = p_a.clamp(0, C - 1)
    tb_s = t_b.clamp(0, C - 1)
    pb_s = p_b.clamp(0, C - 1)

    pair_ok = (
        in_range
        & active.bool()
        & active.bool()[m_safe]
        & bag_has_truth.bool()
        & bag_has_truth.bool()[m_safe]
        & ta_ok
        & pa_ok
        & tb_ok
        & pb_ok
        & cand_valid[ar, ta_s]
        & cand_valid[ar, pa_s]
        & cand_valid[m_safe, tb_s]
        & cand_valid[m_safe, pb_s]
    )

    s = score.float()
    d_a = s[ar, ta_s] - s[ar, pa_s]
    d_b = s[m_safe, tb_s] - s[m_safe, pb_s]
    l_dir = 0.5 * (F.softplus(-d_a) + F.softplus(-d_b))
    l_cross = F.softplus(-0.5 * (d_a + d_b))
    loss_per = 0.5 * l_dir + 0.5 * l_cross
    return (loss_per * pair_ok.float()).sum() / pair_ok.float().sum().clamp(min=1.0)


def absent_bce_loss(
    score: torch.Tensor,  # (B_q, C)
    z_absent: torch.Tensor | None,  # (B_q,)
    cand_valid: torch.Tensor,  # (B_q, C)
    bag_has_truth: torch.Tensor,  # (B_q,) bool (True = present, False = absent)
    active: torch.Tensor,  # (B_q,) bool
) -> torch.Tensor:
    """Calibrated BCE on `logit_absent = z_absent - lse(score)` over present + absent bags."""
    if z_absent is None:
        return score.new_zeros((), dtype=torch.float32)
    act = active.bool() & cand_valid.any(dim=-1)
    lse_c = torch.logsumexp(score.detach().float().masked_fill(~cand_valid, -1e9), dim=-1)
    lse_c = torch.where(act, lse_c, torch.zeros_like(lse_c))
    logit_abs = z_absent.float() - lse_c
    target_abs = (~bag_has_truth.bool()).float()
    bce = F.binary_cross_entropy_with_logits(logit_abs, target_abs, reduction="none")
    return (bce * act.float()).sum() / act.float().sum().clamp(min=1.0)


def r_cross_swapguard_loss(
    r_right: torch.Tensor,  # (B_q, C)
    r_perm: torch.Tensor | None,  # (B_p, C)
    cand_valid: torch.Tensor,  # (B_p, C) or (B_q, C)
    truth_idx: torch.Tensor,  # (B_q,)
    bag_has_truth: torch.Tensor,  # (B_q,)
    active: torch.Tensor,  # (B_q,)
    *,
    perm_target_idx: torch.Tensor | None = None,  # (B_p,) right-arm indices corresponding to each r_perm row
    p_sd_floor: float = 0.05,
    var_weight: float = 1.0,
    truth_contrast_weight: float = 1.0,
    cov_weight: float = 0.5,
    off_weight: float = 0.25,
) -> torch.Tensor:
    """Scale-normalized SwapGuard anti-prior loss (`s3_r_iso_perm_loss` with `p_sd_floor=0.05, var_weight=1.0, z_clip=0.0`)."""
    if r_perm is None or r_perm.shape[0] == 0:
        return r_right.new_zeros((), dtype=torch.float32)
    B_p, C = r_perm.shape
    if perm_target_idx is not None:
        idx = perm_target_idx.to(device=r_right.device, dtype=torch.long)
    else:
        idx = torch.arange(B_p, device=r_right.device, dtype=torch.long)
    cv_in = cand_valid if cand_valid.shape[0] == B_p else cand_valid[idx]
    act = active[idx].bool() & cv_in.any(dim=-1)
    cv = cv_in & act[:, None]
    r_r = r_right[idx].detach().float()
    r_p = r_perm.float()

    cnt = cv.float().sum(dim=-1, keepdim=True)
    cnt_c = cnt.clamp(min=1.0)
    has_two = cnt.squeeze(-1) >= 2.0

    r_mean = torch.where(cv, r_r, 0.0).sum(dim=-1, keepdim=True) / cnt_c
    r_var = (torch.where(cv, (r_r - r_mean).square(), 0.0).sum(dim=-1, keepdim=True) / cnt_c).clamp(min=0.0)
    row_scale = torch.sqrt(r_var + 1e-6).detach().clamp(min=0.35)

    p_mean = torch.where(cv, r_p, 0.0).sum(dim=-1, keepdim=True) / cnt_c
    p_var = (torch.where(cv, (r_p - p_mean).square(), 0.0).sum(dim=-1, keepdim=True) / cnt_c).clamp(min=0.0)
    p_sd = torch.sqrt(p_var + 1e-8).detach().clamp(min=float(p_sd_floor))

    # 1. Scale-normalized variance & optional zero-offset (off_weight=0.0 keeps shift-invariance for log-likelihoods)
    dev_sq = torch.where(cv, ((r_p - p_mean) / row_scale).square(), 0.0).sum(dim=-1) / cnt_c.squeeze(-1)
    if float(off_weight) > 0.0:
        off_sq = torch.where(cv, (r_p / row_scale).square(), 0.0).sum(dim=-1) / cnt_c.squeeze(-1)
        var_term = dev_sq + float(off_weight) * off_sq
    else:
        var_term = dev_sq
    l_var = torch.where(act, var_term, 0.0).sum() / act.float().sum().clamp(min=1.0)

    # 2. Scale-normalized truth-vs-decoy contrast under wrong spectrum
    t_idx_p = truth_idx[idx]
    has_t = act & bag_has_truth[idx].bool() & (t_idx_p >= 0) & (t_idx_p < C)
    tgt = t_idx_p.clamp(0, C - 1)
    col_ar = torch.arange(C, device=r_p.device)[None, :]
    is_t = has_t[:, None] & (col_ar == tgt[:, None]) & cv
    is_d = cv & (~is_t)
    d_cnt = is_d.float().sum(dim=-1)
    t_ok = is_t.any(dim=-1) & (d_cnt >= 1.0)
    t_val = torch.where(is_t, r_p, 0.0).sum(dim=-1)
    d_mean = torch.where(is_d, r_p, 0.0).sum(dim=-1) / d_cnt.clamp(min=1.0)
    t_z = (t_val - d_mean) / p_sd.squeeze(-1)
    l_truth = (t_z.square() * t_ok.float()).sum() / t_ok.float().sum().clamp(min=1.0)

    # 3. Squared correlation between detached real r_right and r_perm
    r_z = torch.where(cv, (r_r - r_mean) / row_scale, 0.0)
    p_z = torch.where(cv, (r_p - p_mean) / p_sd, 0.0)
    cov = (r_z * p_z).sum(dim=-1) / cnt_c.squeeze(-1)
    l_cov = (cov.square() * has_two.float()).sum() / has_two.float().sum().clamp(min=1.0)

    return float(var_weight) * l_var + float(truth_contrast_weight) * l_truth + float(cov_weight) * l_cov


def specduel_foreign_null_loss(
    s_duel_perm: torch.Tensor | None,  # (B_p, C)
    A_neural_perm: torch.Tensor | None,  # (B_p, C, C)
    cand_valid_perm: torch.Tensor,  # (B_p, C)
    bag_spec_gate_right: torch.Tensor,  # (B_q,)
    bag_spec_gate_perm: torch.Tensor | None,  # (B_p,)
    cand_valid_right: torch.Tensor,  # (B_q, C)
) -> tuple[torch.Tensor, torch.Tensor]:
    """SpecDuel foreign-null (`1.5*l_null_ent + 3.0*l_null_quad`) + `l_gate` strictly on A_neural & bag_spec_gate."""
    dev = bag_spec_gate_right.device
    if s_duel_perm is None or A_neural_perm is None or bag_spec_gate_perm is None:
        z = bag_spec_gate_right.new_zeros((), dtype=torch.float32)
        return z, z
    B_p, C = s_duel_perm.shape
    foreign = cand_valid_perm.sum(dim=-1) > 1
    f_supp = cand_valid_perm & foreign[:, None]
    f_size = f_supp.sum(dim=-1).clamp_min(1)

    f_logits = s_duel_perm.float().masked_fill(~f_supp, 0.0)
    f_avg = f_logits.sum(dim=-1) / f_size.float()
    f_lse = f_logits.masked_fill(~(f_supp | ~foreign[:, None]), -torch.inf).logsumexp(dim=-1)
    l_null_ent = (f_lse - f_avg - f_size.float().log()).masked_fill(~foreign, 0.0).sum() / foreign.sum().clamp_min(1)

    eye = torch.eye(C, dtype=torch.bool, device=dev)[None, :, :]
    f_pairs = f_supp[:, :, None] & f_supp[:, None, :] & ~eye
    l_null_quad = (A_neural_perm.float().square() * f_pairs.float()).sum() / f_pairs.float().sum().clamp_min(1.0)

    r_act = (cand_valid_right.sum(dim=-1) > 1).float()
    f_act = foreign.float()
    l_gate_f = (bag_spec_gate_perm.float().square() * f_act).sum() / f_act.sum().clamp_min(1.0)
    l_gate_r = ((1.0 - bag_spec_gate_right.float()).square() * r_act).sum() / r_act.sum().clamp_min(1.0)
    l_gate = 0.75 * l_gate_f + 0.50 * l_gate_r

    return 1.5 * l_null_ent + 3.0 * l_null_quad, l_gate


class _L2SPAnchors(list):
    """List of `(param, ref)` pairs with a cached flat float32 reference vector for 2-kernel L2-SP."""

    def __init__(self, pairs: list[tuple[nn.Parameter, torch.Tensor]]):
        super().__init__(pairs)
        self._ref_flat: torch.Tensor | None = None
        self._ref_dev: torch.device | None = None
        if pairs:
            self._ref_flat = torch.cat([r.detach().float().reshape(-1) for _, r in pairs])
            self._ref_dev = self._ref_flat.device


def build_l2sp_anchors(model: SpecUni) -> list[tuple[nn.Parameter, torch.Tensor]]:
    """Snapshot warm-started ForwardPhysicsV5 parameters for L2-SP regularization."""
    anchors: list[tuple[nn.Parameter, torch.Tensor]] = []
    for p in model.forward_v5.parameters():
        if p.requires_grad:
            anchors.append((p, p.detach().float().clone()))
    return _L2SPAnchors(anchors)


def compute_l2sp(anchors: list[tuple[nn.Parameter, torch.Tensor]]) -> torch.Tensor:
    """Mean squared deviation from warm-start anchors (2 fused kernels instead of ~500 per-param launches)."""
    if not anchors:
        return torch.tensor(0.0)
    dev = anchors[0][0].device
    p_flat = torch.cat([p.reshape(-1) for p, _ in anchors]).float()
    if isinstance(anchors, _L2SPAnchors) and anchors._ref_flat is not None:
        if anchors._ref_dev != dev:
            anchors._ref_flat = anchors._ref_flat.to(dev)
            anchors._ref_dev = dev
        ref_flat = anchors._ref_flat
    else:
        ref_flat = torch.cat([ref.to(dev, dtype=torch.float32).reshape(-1) for _, ref in anchors])
    return (p_flat - ref_flat).square().mean()


def build_specuni_param_groups(
    model: SpecUni,
    *,
    base_lr: float = 3e-4,
    head_lr_scale: float = 1.0,
    new_module_prefixes: tuple[str, ...] = (),
    reg_module_prefixes: tuple[str, ...] = (),
    reg_lr_scale: float = 1.0,
    reg_weight_decay: float | None = None,
    backbone_lr_scale: float = 0.15,
    bottom_gnn_lr_scale: float | None = None,
    bottom_gnn_layers: int = 3,
    cascade_lr_scale: float = 0.05,
    weight_decay: float = 0.02,
    freeze_bottom_gnn_layers: int = 0,
) -> list[dict]:
    """Parameter groups enforcing layer-wise GNN LR (`bottom_gnn_lr_scale` / `backbone_lr_scale`, `0.05x` on cascade/`item_out`)."""
    if freeze_bottom_gnn_layers > 0:
        for attr in ("atom_emb", "spd_bias", "bond_bias", "global_tok"):
            mod_or_p = getattr(model.forward_v5.mol, attr, None)
            if isinstance(mod_or_p, nn.Parameter):
                mod_or_p.requires_grad_(False)
            elif isinstance(mod_or_p, nn.Module):
                for p in mod_or_p.parameters():
                    p.requires_grad_(False)
        for idx, layer in enumerate(model.forward_v5.mol.layers):
            if idx < freeze_bottom_gnn_layers:
                for p in layer.parameters():
                    p.requires_grad_(False)

    reg_decay, reg_nodecay = [], []
    new_decay, new_nodecay = [], []
    head_decay, head_nodecay = [], []
    bb_decay, bb_nodecay = [], []
    bot_decay, bot_nodecay = [], []
    cas_decay, cas_nodecay = [], []

    bottom_prefixes = tuple(f"forward_v5.mol.layers.{i}." for i in range(max(0, int(bottom_gnn_layers)))) + (
        "forward_v5.mol.atom_emb.",
        "forward_v5.mol.spd_bias.",
        "forward_v5.mol.bond_bias.",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "ln" in name
        if reg_module_prefixes and name.startswith(reg_module_prefixes):
            (reg_nodecay if is_nodecay else reg_decay).append(p)
        elif new_module_prefixes and name.startswith(new_module_prefixes):
            (new_nodecay if is_nodecay else new_decay).append(p)
        elif name.startswith("forward_v5."):
            is_cas = (
                name.startswith("forward_v5.frag_set.")
                or name.startswith("forward_v5.item_out.")
                or name.startswith("forward_v5.obs.")
            )
            if is_cas:
                (cas_nodecay if is_nodecay else cas_decay).append(p)
            elif bottom_gnn_lr_scale is not None and name.startswith(bottom_prefixes):
                (bot_nodecay if is_nodecay else bot_decay).append(p)
            else:
                (bb_nodecay if is_nodecay else bb_decay).append(p)
        else:
            (head_nodecay if is_nodecay else head_decay).append(p)

    reg_wd = weight_decay if reg_weight_decay is None else float(reg_weight_decay)
    groups = []
    specs: list[tuple[list[nn.Parameter], float, float]] = [
        (reg_decay, base_lr * reg_lr_scale, reg_wd),
        (reg_nodecay, base_lr * reg_lr_scale, 0.0),
        (new_decay, base_lr, weight_decay),
        (new_nodecay, base_lr, 0.0),
        (head_decay, base_lr * head_lr_scale, weight_decay),
        (head_nodecay, base_lr * head_lr_scale, 0.0),
        (bb_decay, base_lr * backbone_lr_scale, weight_decay),
        (bb_nodecay, base_lr * backbone_lr_scale, 0.0),
        (cas_decay, base_lr * cascade_lr_scale, weight_decay),
        (cas_nodecay, base_lr * cascade_lr_scale, 0.0),
    ]
    if bottom_gnn_lr_scale is not None:
        specs.extend(
            [
                (bot_decay, base_lr * bottom_gnn_lr_scale, weight_decay),
                (bot_nodecay, base_lr * bottom_gnn_lr_scale, 0.0),
            ]
        )
    for params, lr, wd in specs:
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return groups


def compute_specuni_loss(
    out: SpecUniOut,
    *,
    truth_idx: torch.Tensor,
    cand_valid: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    truth_inst_mask: torch.Tensor | None = None,
    # Wrong-spectrum SwapGuard pass outputs (optional)
    score_perm: torch.Tensor | None = None,
    ll_fwd_perm: torch.Tensor | None = None,
    r_cross_perm: torch.Tensor | None = None,
    s_duel_perm: torch.Tensor | None = None,
    A_neural_perm: torch.Tensor | None = None,
    bag_spec_gate_perm: torch.Tensor | None = None,
    cand_valid_perm: torch.Tensor | None = None,
    perm_target_idx: torch.Tensor | None = None,
    l2sp_anchors: list[tuple[nn.Parameter, torch.Tensor]] | None = None,
    # Weights
    absent_weight: float = 0.25,
    bilat_gen_weight: float = 0.25,
    s3_perm_weight: float = 0.25,
    fwd_perm_weight: float = 0.0,
    shuf_batch_var_weight: float = 0.0,
    p_sd_floor: float = 0.05,
    var_weight: float = 1.0,
    duel_null_weight: float = 1.0,
    rel_weight: float = 0.01,
    l2sp_weight: float = 1e-2,
    aux_rcross_weight: float = 0.35,
    aux_rcross0_weight: float = 0.0,
    aux_duel_weight: float = 0.20,
    ce_aux_weight: float = 0.0,
    recip_partner_idx: torch.Tensor | None = None,
    recip_mate_bag: torch.Tensor | None = None,
    recip_weight: float = 0.0,
    detach_fwd_from_list: bool = True,
) -> SpecUniLossOut:
    """Complete anti-interference SpecUni v1 training objective.

    Anti-interference firewall:
      - `detach_fwd_from_list=True` blocks discriminative `L_list` from injecting corpus-prior drift
        into Head 1's calibrated generative emission (`LL_fwd` stays supervised strictly by `L_bilat_gen`).
      - Auxiliary `listwise(r_cross)` & `listwise(s_duel)` prevent residual collapse under SwapGuard reg.
    """
    if detach_fwd_from_list:
        if out.score_fwd_detached is not None:
            score_list = out.score_fwd_detached
        else:
            score_list = out.score - out.ll_fwd + out.ll_fwd.detach()
    else:
        score_list = out.score
    l_list = listwise_present_loss(score_list, truth_idx, cand_valid, bag_has_truth, active)
    if aux_rcross_weight > 0.0:
        l_list = l_list + float(aux_rcross_weight) * listwise_present_loss(
            out.r_cross, truth_idx, cand_valid, bag_has_truth, active
        )
    if aux_rcross0_weight > 0.0 and out.r_cross_0 is not None:
        l_list = l_list + float(aux_rcross0_weight) * listwise_present_loss(
            out.r_cross_0, truth_idx, cand_valid, bag_has_truth, active
        )
    if aux_duel_weight > 0.0:
        l_list = l_list + float(aux_duel_weight) * listwise_present_loss(
            out.s_duel, truth_idx, cand_valid, bag_has_truth, active
        )
    l_absent = absent_bce_loss(out.score, out.z_absent, cand_valid, bag_has_truth, active)

    # Live 0.25 * L_bilat_gen truth-scan anchor keeping Forward-v5-v3 calibrated! (zero GPU->CPU sync)
    if out.bilateral_ll_inst is not None and truth_inst_mask is not None:
        tm = truth_inst_mask.bool()
        l_bilat_gen = -torch.where(tm, out.bilateral_ll_inst.float(), torch.zeros_like(out.bilateral_ll_inst, dtype=torch.float32)).sum() / tm.float().sum().clamp(min=1.0)
    else:
        l_bilat_gen = out.score.new_zeros((), dtype=torch.float32)

    # Dual SwapGuard regularization:
    #   (a) s3_r_iso_perm_loss on r_cross
    cv_p = cand_valid if cand_valid_perm is None else cand_valid_perm
    l_rcross_perm = r_cross_swapguard_loss(
        out.r_cross, r_cross_perm, cv_p, truth_idx, bag_has_truth, active,
        perm_target_idx=perm_target_idx,
        p_sd_floor=p_sd_floor, var_weight=var_weight,
    )
    #   (b) SpecDuel foreign-null strictly on A_neural, s_duel_perm, and bag_spec_gate
    l_duel_null, l_duel_gate = specduel_foreign_null_loss(
        s_duel_perm, A_neural_perm, cv_p, out.bag_spec_gate, bag_spec_gate_perm, cand_valid
    )
    #   (c) Optional shift-invariant SwapGuard anti-prior loss directly on Head-1 ll_fwd (off_weight=0.0)
    if float(fwd_perm_weight) > 0.0 and ll_fwd_perm is not None:
        l_fwd_perm = r_cross_swapguard_loss(
            out.ll_fwd,
            ll_fwd_perm,
            cv_p,
            truth_idx,
            bag_has_truth,
            active,
            perm_target_idx=perm_target_idx,
            p_sd_floor=p_sd_floor,
            var_weight=var_weight,
            off_weight=0.0,
        )
    else:
        l_fwd_perm = out.score.new_zeros((), dtype=torch.float32)

    #   (d) Cross-batch foreign-spectrum invariance regularizer on unified score_perm (prevents unfrozen GNN prior leak)
    if float(shuf_batch_var_weight) > 0.0 and score_perm is not None:
        l_shuf_batch_var = r_cross_swapguard_loss(
            out.score,
            score_perm,
            cv_p,
            truth_idx,
            bag_has_truth,
            active,
            perm_target_idx=perm_target_idx,
            p_sd_floor=p_sd_floor,
            var_weight=var_weight,
            off_weight=0.0,
        )
    else:
        l_shuf_batch_var = out.score.new_zeros((), dtype=torch.float32)

    if out.rel_logit is not None and out.rel_logit.numel() > 0:
        l_rel = out.rel_logit.float().square().mean()
    else:
        l_rel = out.score.new_zeros((), dtype=torch.float32)

    l_l2sp = compute_l2sp(l2sp_anchors) if l2sp_anchors else out.score.new_zeros((), dtype=torch.float32)

    if (
        ce_aux_weight > 0.0
        and out.ce_hat is not None
        and out.ce_true_eff is not None
        and out.ce_has_true is not None
    ):
        ce_m = out.ce_has_true.float()
        ce_err = F.smooth_l1_loss(
            out.ce_hat.float() / 25.0,
            out.ce_true_eff.detach().float() / 25.0,
            beta=0.4,
            reduction="none",
        )
        l_ce_aux = (ce_err * ce_m).sum() / ce_m.sum().clamp(min=1.0)
    else:
        l_ce_aux = out.score.new_zeros((), dtype=torch.float32)

    if recip_weight > 0.0 and recip_partner_idx is not None and recip_mate_bag is not None:
        l_recip = reciprocal_isomer_loss(
            score_list, truth_idx, recip_partner_idx, recip_mate_bag, cand_valid, bag_has_truth, active
        )
    else:
        l_recip = out.score.new_zeros((), dtype=torch.float32)

    total = (
        l_list
        + float(absent_weight) * l_absent
        + float(bilat_gen_weight) * l_bilat_gen
        + float(s3_perm_weight) * l_rcross_perm
        + float(fwd_perm_weight) * l_fwd_perm
        + float(shuf_batch_var_weight) * l_shuf_batch_var
        + float(duel_null_weight) * (l_duel_null + l_duel_gate)
        + float(rel_weight) * l_rel
        + float(l2sp_weight) * l_l2sp
        + float(ce_aux_weight) * l_ce_aux
        + float(recip_weight) * l_recip
    )
    return SpecUniLossOut(
        total=total,
        l_list=l_list,
        l_absent=l_absent,
        l_bilat_gen=l_bilat_gen,
        l_rcross_perm=l_rcross_perm,
        l_duel_null=l_duel_null,
        l_duel_gate=l_duel_gate,
        l_rel=l_rel,
        l_l2sp=l_l2sp,
        l_ce_aux=l_ce_aux,
        l_recip=l_recip,
        l_fwd_perm=l_fwd_perm,
        l_shuf_batch_var=l_shuf_batch_var,
    )
