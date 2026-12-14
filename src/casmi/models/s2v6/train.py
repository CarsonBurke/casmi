from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.core import device as casmi_device
from casmi.pipeline.crossfit import ROOT

from .model import D_BIO_PRIOR, S2V6_SCHEMA, S2V6Config, SpecMolFormerS2V6
from .pack import S2V6BucketSlab, build_bucket_slabs_from_shards

RUNS = ROOT / "runs/s2v6_ranker"
_BAG_JITTER_COLS = (0, 1, 4, 5, 6, 7, 8)


@dataclass
class S2V6TrainConfig:
    model: S2V6Config = field(default_factory=S2V6Config)
    batch_bags: int = 0
    stage_a_epochs: int = 24
    stage_b_epochs: int = 16
    stage_b_oof_folds: int = 5
    lr: float = 5e-4
    stage_b_lr: float = 5e-3
    weight_decay: float = 0.02
    warmup_frac: float = 0.08
    min_lr_frac: float = 0.05
    ema_decay: float = 0.995
    max_grad_norm: float = 1.0
    margin_weight: float = 0.35
    margin_tau: float = 1.5
    iso_weight: float = 0.25
    absent_weight: float = 0.35
    z_reg: float = 5e-4
    bio_reg: float = 2e-2
    cand_drop_p: float = 0.10
    score_jitter: float = 0.02
    val_frac: float = 0.12
    seed: int = 0
    compile_model: bool = True

    def record(self) -> dict:
        return asdict(self)


def _gpu_augment(
    batch: dict[str, torch.Tensor],
    targets: torch.Tensor,
    cand_drop_p: float,
    score_jitter: float,
    bag_cols_t: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if cand_drop_p <= 0.0 and score_jitter <= 0.0:
        return batch
    out = dict(batch)
    cand_valid = batch["cand_valid"]
    b_n, k_n = cand_valid.shape
    if cand_drop_p > 0.0 and k_n > 4:
        t_safe = targets.clamp(min=0, max=k_n - 1)
        drop = (torch.rand((b_n, k_n), device=cand_valid.device) < cand_drop_p) & cand_valid
        drop.scatter_(1, t_safe[:, None], False)
        keep = cand_valid & (~drop)
        cand_valid = torch.where(keep.sum(dim=1, keepdim=True) >= 2, keep, cand_valid)
        out["cand_valid"] = cand_valid
    cx: torch.Tensor | None = None
    if cand_drop_p > 0.0 and k_n > 4 and ("formula_id" in batch or "same_f" in batch):
        cx = batch["cand_x"].clone()
        sf = (
            batch["same_f"].bool()
            if "same_f" in batch
            else (batch["formula_id"][:, :, None] == batch["formula_id"][:, None, :])
        )
        n_sf = (sf & cand_valid[:, :, None] & cand_valid[:, None, :]).sum(dim=-1).float()
        cx[:, :, 90] = (torch.log1p(n_sf) * 0.25).to(cx.dtype)
    if score_jitter > 0.0:
        if cx is None:
            cx = batch["cand_x"].clone()
        dt = cx.dtype
        has_bag = (cx[:, :, 13:14] > 0.5).to(dt)
        noise_b = torch.randn((b_n, k_n, len(_BAG_JITTER_COLS)), device=cx.device, dtype=dt) * (score_jitter * has_bag)
        cx.index_add_(2, bag_cols_t, noise_b)
        has_iso = (cx[:, :, 71:72] > 0.5).to(dt)
        noise_i = torch.randn((b_n, k_n, 6), device=cx.device, dtype=dt) * (score_jitter * has_iso)
        cx[:, :, 72:78] = cx[:, :, 72:78] + noise_i
        if "iso_score_ref" in batch:
            iso_r = batch["iso_score_ref"].clone()
            iso_r = iso_r + (noise_i[:, :, 0] + noise_i[:, :, 3] + noise_i[:, :, 5]).to(iso_r.dtype) * 5.0
            out["iso_score_ref"] = iso_r
    if cx is not None:
        out["cand_x"] = cx
    return out


def _lambda_rr_margin_loss(
    scores: torch.Tensor,
    val: torch.Tensor,
    t_safe: torch.Tensor,
    w_t: torch.Tensor,
    w_den: torch.Tensor,
    margin_tau: float,
) -> torch.Tensor:
    b_n, k_n = scores.shape
    dev = scores.device
    ar_b = torch.arange(b_n, device=dev)
    neg = float("-inf")
    t_eye = F.one_hot(t_safe, k_n).bool()
    rivals = val & ~t_eye
    has_riv = rivals.any(dim=-1, keepdim=True)

    s_det = torch.where(val, scores.detach(), neg)
    idx_k = torch.arange(k_n, device=dev)
    ranks = (
        (s_det[:, None, :] > s_det[:, :, None])
        | ((s_det[:, None, :] == s_det[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None]))
    ).sum(dim=-1)
    rr_all = 1.0 / (ranks.float() + 1.0)
    rr_t = rr_all[ar_b, t_safe][:, None]
    delta_rr = (rr_t - rr_all).abs().clamp(min=0.02)

    riv_lg = torch.where(rivals, s_det / margin_tau, neg)
    p_s = (
        torch.where(
            has_riv,
            F.softmax(torch.where(has_riv, riv_lg, torch.zeros_like(riv_lg)), dim=-1),
            torch.zeros_like(riv_lg),
        )
        * rivals.float()
    )
    w_riv = p_s * delta_rr * rivals.float() * 2.0
    s_pos = scores[ar_b, t_safe][:, None]
    marg = (w_riv * F.softplus(-(s_pos - scores))).sum(dim=-1)
    return (marg * w_t).sum() / w_den


def _stage_a_loss_tensors(
    out: dict[str, torch.Tensor],
    cand_valid: torch.Tensor,
    targets: torch.Tensor,
    is_absent: torch.Tensor,
    weights: torch.Tensor,
    margin_weight: float,
    margin_tau: float,
    iso_weight: float,
    absent_weight: float,
    z_reg: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_spec = out["s_spec"].float()
    abs_lg = out["absent_logit"].float()
    val = cand_valid.bool()
    same_f = out["same_f"].bool()
    b_n, k_n = s_spec.shape
    dev = s_spec.device
    ar_b = torch.arange(b_n, device=dev)
    neg = float("-inf")

    has_t = (targets >= 0) & (targets < k_n) & (~is_absent)
    t_safe = targets.clamp(min=0, max=max(k_n - 1, 0))
    t_val = has_t & val[ar_b, t_safe] & (val.sum(dim=-1) >= 2)
    w_t = weights * t_val.float()
    w_den = w_t.sum().clamp(min=1e-6)

    s_m = torch.where(val, s_spec, neg)
    ce_full = F.cross_entropy(torch.where(t_val[:, None], s_m, torch.zeros_like(s_m)), t_safe, reduction="none")
    l_ce = (ce_full * w_t).sum() / w_den

    l_marg = _lambda_rr_margin_loss(s_spec, val, t_safe, w_t, w_den, margin_tau)

    t_eye = F.one_hot(t_safe, k_n).bool()
    t_same = (same_f[ar_b, t_safe] | t_eye) & val
    n_t_same = t_same.sum(dim=-1)
    n_val_b = val.sum(dim=-1)
    has_iso = t_val & (n_t_same >= 2) & (n_t_same < n_val_b)
    s_iso_m = torch.where(t_same, s_spec, neg)
    ce_iso = F.cross_entropy(torch.where(has_iso[:, None], s_iso_m, torch.zeros_like(s_iso_m)), t_safe, reduction="none")
    w_iso = weights * has_iso.float()
    l_iso = (ce_iso * w_iso).sum() / w_iso.sum().clamp(min=1e-6)

    lam = max(0.0, min(float(iso_weight), 0.5))
    ce_bal = torch.where(has_iso, (1.0 - lam) * ce_full + lam * ce_iso, ce_full)
    l_ce_bal = (ce_bal * w_t).sum() / w_den

    l_z = ((s_spec * s_spec) * val.float()).sum() / val.float().sum().clamp(min=1.0)
    l_abs = F.binary_cross_entropy_with_logits(abs_lg, is_absent.float(), reduction="none")
    l_abs = (l_abs * weights).sum() / weights.sum().clamp(min=1e-6)

    loss = l_ce_bal + margin_weight * l_marg + absent_weight * l_abs + z_reg * l_z
    pred = s_m.argmax(dim=-1)
    top1 = ((pred == t_safe).float() * t_val.float()).sum() / t_val.float().sum().clamp(min=1.0)
    stats = torch.stack((loss.detach(), l_ce.detach(), l_marg.detach(), l_iso.detach(), l_abs.detach(), top1.detach()))
    return loss, stats


def _stage_b_loss_cached(
    s_j: torch.Tensor,
    delta_bio: torch.Tensor,
    same_f: torch.Tensor,
    cand_valid: torch.Tensor,
    targets: torch.Tensor,
    is_absent: torch.Tensor,
    weights: torch.Tensor,
    margin_tau: float,
    bio_reg: float = 2e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    val = cand_valid.bool()
    b_n, k_n = s_j.shape
    dev = s_j.device
    ar_b = torch.arange(b_n, device=dev)
    neg = float("-inf")

    has_t = (targets >= 0) & (targets < k_n) & (~is_absent)
    t_safe = targets.clamp(min=0, max=max(k_n - 1, 0))
    t_val = has_t & val[ar_b, t_safe] & (val.sum(dim=-1) >= 2)
    w_t = weights * t_val.float()
    w_den = w_t.sum().clamp(min=1e-6)

    s_m = torch.where(val, s_j, neg)
    ce_full = F.cross_entropy(torch.where(t_val[:, None], s_m, torch.zeros_like(s_m)), t_safe, reduction="none")
    l_ce = (ce_full * w_t).sum() / w_den

    t_eye = F.one_hot(t_safe, k_n).bool()
    t_same = (same_f.bool()[ar_b, t_safe] | t_eye) & val
    n_t_same = t_same.sum(dim=-1)
    n_val_b = val.sum(dim=-1)
    has_iso = t_val & (n_t_same >= 2) & (n_t_same < n_val_b)
    s_iso_m = torch.where(t_same, s_j, neg)
    ce_iso = F.cross_entropy(torch.where(has_iso[:, None], s_iso_m, torch.zeros_like(s_iso_m)), t_safe, reduction="none")
    ce_bal = torch.where(has_iso, 0.75 * ce_full + 0.25 * ce_iso, ce_full)
    l_ce_bal = (ce_bal * w_t).sum() / w_den

    l_marg = _lambda_rr_margin_loss(s_j, val, t_safe, w_t, w_den, margin_tau)
    l_reg = ((delta_bio * delta_bio) * val.float()).sum() / val.float().sum().clamp(min=1.0)
    loss = l_ce_bal + 0.25 * l_marg + float(bio_reg) * l_reg
    pred = s_m.argmax(dim=-1)
    top1 = ((pred == t_safe).float() * t_val.float()).sum() / t_val.float().sum().clamp(min=1.0)
    return loss, torch.stack((loss.detach(), l_ce.detach(), top1.detach()))


def _stage_a_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    targets: torch.Tensor,
    is_absent: torch.Tensor,
    weights: torch.Tensor,
    cfg: S2V6TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    if "same_f" not in out:
        out = {**out, "same_f": batch["same_f"]}
    loss, st = _stage_a_loss_tensors(
        out,
        batch["cand_valid"],
        targets,
        is_absent,
        weights,
        cfg.margin_weight,
        cfg.margin_tau,
        cfg.iso_weight,
        cfg.absent_weight,
        cfg.z_reg,
    )
    vals = st.cpu().tolist()
    return loss, dict(zip(("loss", "ce", "marg", "iso", "abs", "top1"), vals, strict=True))


def _stage_b_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    targets: torch.Tensor,
    is_absent: torch.Tensor,
    weights: torch.Tensor,
    cfg: S2V6TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    sf = batch["same_f"] if "same_f" in batch else (batch["formula_id"][:, :, None] == batch["formula_id"][:, None, :])
    loss, st = _stage_b_loss_cached(
        out["s_joint"].float(),
        out["delta_bio"].float(),
        sf,
        batch["cand_valid"],
        targets,
        is_absent,
        weights,
        cfg.margin_tau,
        cfg.bio_reg,
    )
    vals = st.cpu().tolist()
    return loss, dict(zip(("loss", "ce", "top1"), vals, strict=True))


def _gpu_rank_vec(
    scores: torch.Tensor,
    cand_valid: torch.Tensor,
    target: torch.Tensor,
    is_absent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b_n, k_n = scores.shape
    dev = scores.device
    ar_b = torch.arange(b_n, device=dev)
    t_safe = target.clamp(min=0, max=max(k_n - 1, 0))
    val = cand_valid.bool()
    pres = (~is_absent) & (target >= 0) & (target < k_n) & val[ar_b, t_safe]
    s_m = torch.where(val, scores.float(), float("-inf"))
    s_t = s_m[ar_b, t_safe][:, None]
    idx = torch.arange(k_n, device=dev)[None, :]
    rank = ((s_m > s_t) | ((s_m == s_t) & (idx < t_safe[:, None]))).sum(dim=-1)
    rr = torch.where(rank < 25, 1.0 / (rank.float() + 1.0), torch.zeros_like(rank, dtype=torch.float32))
    return rr, (rank == 0).float(), pres


def _macro_cell_rr(
    rr_vec: torch.Tensor,
    pres_vec: torch.Tensor,
    cell_vec: torch.Tensor,
) -> float:
    p_m = pres_vec.bool()
    if not p_m.any():
        return 0.0
    rr_p = rr_vec[p_m].float()
    overall = float(rr_p.mean().item())
    c_p = cell_vec[p_m].long()
    cell_means: list[float] = []
    for cid in torch.unique(c_p).tolist():
        cm = c_p == int(cid)
        if int(cm.sum().item()) >= 3:
            cell_means.append(float(rr_p[cm].mean().item()))
    if len(cell_means) < 2:
        return overall
    return 0.5 * overall + 0.5 * float(sum(cell_means) / float(len(cell_means)))


def _bucket_batch_size(slab: S2V6BucketSlab, cfg: S2V6TrainConfig, is_cuda: bool) -> int:
    if cfg.batch_bags > 0:
        return int(cfg.batch_bags)
    if not is_cuda:
        return 32
    cells = max(max(slab.kb, 16) * max(slab.pb, 16), (max(slab.kb, 16) * max(slab.kb, 16)) // 2)
    return max(32, min(512, 524_288 // cells))


class _FastEMA:
    def __init__(self, model: torch.nn.Module):
        self.params = [p for p in model.parameters() if p.is_floating_point()]
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self, decay: float) -> None:
        if not self.params:
            return
        torch._foreach_mul_(self.shadow, float(decay))
        torch._foreach_add_(self.shadow, [p.detach() for p in self.params], alpha=1.0 - float(decay))

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> list[torch.Tensor]:
        bak = [p.detach().clone() for p in self.params]
        torch._foreach_copy_(self.params, self.shadow)
        return bak

    @torch.no_grad()
    def restore(self, bak: list[torch.Tensor]) -> None:
        torch._foreach_copy_(self.params, bak)

    @torch.no_grad()
    def state_dict(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        bak = self.copy_to(model)
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.restore(bak)
        return sd

    @torch.no_grad()
    def reset_from_model(self) -> None:
        torch._foreach_copy_(self.shadow, [p.detach() for p in self.params])


@torch.inference_mode()
def _eval_slabs(
    model: SpecMolFormerS2V6,
    slabs: list[S2V6BucketSlab],
    dev: torch.device,
    amp_dt: torch.dtype,
    use_amp: bool,
    cfg: S2V6TrainConfig,
    *,
    alpha_bio: float = 0.0,
) -> dict[str, float]:
    model.eval()
    is_cuda = dev.type == "cuda"
    rr_s_l: list[torch.Tensor] = []
    t1_s_l: list[torch.Tensor] = []
    rr_j_l: list[torch.Tensor] = []
    t1_j_l: list[torch.Tensor] = []
    pr_l: list[torch.Tensor] = []
    cl_l: list[torch.Tensor] = []
    abs_bce_sum = torch.zeros((), device=dev, dtype=torch.float32)
    n_tot = 0

    for sl in slabs:
        bs = max(_bucket_batch_size(sl, cfg, is_cuda) * 2, 64)
        idx_dev = dev if sl.on_gpu else torch.device("cpu")
        for lo in range(0, sl.n, bs):
            hi = min(lo + bs, sl.n)
            idx = torch.arange(lo, hi, device=idx_dev, dtype=torch.long)
            batch, tgt, is_abs, _, _ = sl.gather(idx, dev)
            cid = sl.cell_id.index_select(0, idx).to(dev)
            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=use_amp):
                out = model(batch, alpha_bio=alpha_bio)
            rr_s, t1_s, pr_s = _gpu_rank_vec(out["s_spec"], batch["cand_valid"], tgt, is_abs)
            rr_j, t1_j, _ = _gpu_rank_vec(out["s_joint"], batch["cand_valid"], tgt, is_abs)
            rr_s_l.append(rr_s)
            t1_s_l.append(t1_s)
            rr_j_l.append(rr_j)
            t1_j_l.append(t1_j)
            pr_l.append(pr_s)
            cl_l.append(cid)
            abs_bce_sum += F.binary_cross_entropy_with_logits(
                out["absent_logit"].float(), is_abs.float(), reduction="sum"
            )
            n_tot += hi - lo

    if not pr_l:
        return {
            "rr_spec": 0.0,
            "rr_spec_macro": 0.0,
            "t1_spec": 0.0,
            "rr_joint": 0.0,
            "rr_joint_macro": 0.0,
            "t1_joint": 0.0,
            "abs_bce": 0.0,
            "n_pres": 0,
        }
    rr_s_all = torch.cat(rr_s_l)
    t1_s_all = torch.cat(t1_s_l)
    rr_j_all = torch.cat(rr_j_l)
    t1_j_all = torch.cat(t1_j_l)
    pr_all = torch.cat(pr_l)
    cl_all = torch.cat(cl_l)
    n_p = int(pr_all.sum().item())
    if n_p > 0:
        rr_s_val = float(rr_s_all[pr_all].mean().item())
        t1_s_val = float(t1_s_all[pr_all].mean().item())
        rr_j_val = float(rr_j_all[pr_all].mean().item())
        t1_j_val = float(t1_j_all[pr_all].mean().item())
        rr_s_mac = _macro_cell_rr(rr_s_all, pr_all, cl_all)
        rr_j_mac = _macro_cell_rr(rr_j_all, pr_all, cl_all)
    else:
        rr_s_val = t1_s_val = rr_j_val = t1_j_val = rr_s_mac = rr_j_mac = 0.0
    return {
        "rr_spec": round(rr_s_val, 4),
        "rr_spec_macro": round(rr_s_mac, 4),
        "t1_spec": round(t1_s_val, 4),
        "rr_joint": round(rr_j_val, 4),
        "rr_joint_macro": round(rr_j_mac, 4),
        "t1_joint": round(t1_j_val, 4),
        "abs_bce": round(float(abs_bce_sum.item()) / max(n_tot, 1), 4) if n_tot > 0 else 0.0,
        "n_pres": n_p,
    }


@torch.inference_mode()
def _cache_stage_a_outputs(
    model: SpecMolFormerS2V6,
    slabs: list[S2V6BucketSlab],
    dev: torch.device,
    amp_dt: torch.dtype,
    use_amp: bool,
    cfg: S2V6TrainConfig,
    *,
    subset_idx: list[torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    model.eval()
    is_cuda = dev.type == "cuda"
    n_tot = sum(s.n for s in slabs) if subset_idx is None else sum(int(ix.numel()) for ix in subset_idx)
    k_max = max((s.kb for s in slabs), default=1)
    s_spec = torch.zeros((n_tot, k_max), device=dev, dtype=torch.float32)
    bio_prior = torch.zeros((n_tot, k_max, D_BIO_PRIOR), device=dev, dtype=torch.float32)
    cand_valid = torch.zeros((n_tot, k_max), device=dev, dtype=torch.bool)
    same_f = torch.zeros((n_tot, k_max, k_max), device=dev, dtype=torch.bool)
    top_expl = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
    top_llgen = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
    target = torch.full((n_tot,), -1, device=dev, dtype=torch.long)
    is_absent = torch.zeros((n_tot,), device=dev, dtype=torch.bool)
    weight_b = torch.ones((n_tot,), device=dev, dtype=torch.float32)
    cell_id = torch.zeros((n_tot,), device=dev, dtype=torch.long)
    absent_logit = torch.zeros((n_tot,), device=dev, dtype=torch.float32)

    off = 0
    for si, sl in enumerate(slabs):
        bs = max(_bucket_batch_size(sl, cfg, is_cuda) * 2, 64)
        idx_dev = dev if sl.on_gpu else torch.device("cpu")
        all_ix = (
            torch.arange(sl.n, device=idx_dev, dtype=torch.long)
            if subset_idx is None
            else subset_idx[si].to(idx_dev)
        )
        n_sl = int(all_ix.numel())
        for lo in range(0, n_sl, bs):
            hi = min(lo + bs, n_sl)
            m = hi - lo
            idx = all_ix[lo:hi]
            batch, tgt, is_abs, _, wb = sl.gather(idx, dev)
            cid = sl.cell_id.index_select(0, idx).to(dev)
            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=use_amp):
                st = model.forward_stage_a(batch)
            s_spec[off : off + m, : sl.kb] = st["s_spec"].float()
            bio_prior[off : off + m, : sl.kb] = batch["bio_prior"].float()
            cand_valid[off : off + m, : sl.kb] = batch["cand_valid"]
            same_f[off : off + m, : sl.kb, : sl.kb] = st["same_f"].bool()
            top_expl[off : off + m] = st["top_expl"].float()
            top_llgen[off : off + m] = st["top_llgen"].float()
            target[off : off + m] = tgt
            is_absent[off : off + m] = is_abs
            weight_b[off : off + m] = wb
            cell_id[off : off + m] = cid
            absent_logit[off : off + m] = st["absent_logit"].float()
            off += m
    return {
        "s_spec": s_spec,
        "bio_prior": bio_prior,
        "cand_valid": cand_valid,
        "same_f": same_f,
        "top_expl": top_expl,
        "top_llgen": top_llgen,
        "target": target,
        "is_absent": is_absent,
        "weight_b": weight_b,
        "cell_id": cell_id,
        "absent_logit": absent_logit,
    }


def _concat_caches(caches: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if len(caches) == 1:
        return caches[0]
    keys = list(caches[0].keys())
    return {k: torch.cat([c[k] for c in caches], dim=0) for k in keys}


def _fit_stage_a_on_slabs(
    tr_slabs: list[S2V6BucketSlab],
    va_slabs: list[S2V6BucketSlab] | None,
    cand_active_mask: torch.Tensor,
    cfg: S2V6TrainConfig,
    dev: torch.device,
    amp_dt: torch.dtype,
    use_amp: bool,
    *,
    epochs: int,
    seed_offset: int = 0,
    tr_subset_idx: list[torch.Tensor] | None = None,
    log_fh=None,
    t0: float = 0.0,
) -> tuple[SpecMolFormerS2V6, dict[str, torch.Tensor], float]:
    is_cuda = dev.type == "cuda"
    torch.manual_seed(cfg.seed + seed_offset)
    model = SpecMolFormerS2V6(cfg.model).to(dev)
    with torch.no_grad():
        model.cand_active_mask.copy_(cand_active_mask)
    ema = _FastEMA(model)
    bag_cols_t = torch.tensor(_BAG_JITTER_COLS, device=dev, dtype=torch.long)

    def _stage_a_fwd_loss(
        batch: dict[str, torch.Tensor],
        tgt: torch.Tensor,
        is_abs: torch.Tensor,
        wt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = model.forward_stage_a(batch)
        return _stage_a_loss_tensors(
            out,
            batch["cand_valid"],
            tgt,
            is_abs,
            wt,
            cfg.margin_weight,
            cfg.margin_tau,
            cfg.iso_weight,
            cfg.absent_weight,
            cfg.z_reg,
        )

    step_fn = _stage_a_fwd_loss
    if is_cuda and cfg.compile_model and tr_subset_idx is None:
        lim = max(64, len(tr_slabs) * 4)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, lim)
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, lim)
        step_fn = torch.compile(_stage_a_fwd_loss, dynamic=False, fullgraph=True)

    bucket_bs = [_bucket_batch_size(sl, cfg, is_cuda) for sl in tr_slabs]
    slab_lens = [
        sl.n if tr_subset_idx is None else int(tr_subset_idx[si].numel())
        for si, sl in enumerate(tr_slabs)
    ]
    n_tr_total = sum(slab_lens)
    steps_per_ep = sum(
        (max(1, (n_s + bs - 1) // bs) if n_s > 0 else 0)
        for n_s, bs in zip(slab_lens, bucket_bs, strict=True)
    )
    eff_b = float(n_tr_total) / float(max(steps_per_ep, 1))
    eff_lr = cfg.lr * math.sqrt(max(eff_b / 32.0, 1.0)) if cfg.batch_bags <= 0 else cfg.lr
    eff_ema = min(0.999, cfg.ema_decay ** max(eff_b / 32.0, 1.0)) if cfg.batch_bags <= 0 else cfg.ema_decay

    opt_a = torch.optim.AdamW(
        model.parameters(),
        lr=eff_lr,
        weight_decay=cfg.weight_decay,
        fused=is_cuda,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and amp_dt == torch.float16))
    tot_a = max(1, epochs * max(steps_per_ep, 1))
    warm_a = max(1, int(tot_a * cfg.warmup_frac))

    rng = np.random.default_rng(cfg.seed + 17 + seed_offset)
    best_sel = -1.0
    best_rr = 0.0
    best_sd = ema.state_dict(model)
    step_a = 0
    stat_keys = ("loss", "ce", "marg", "iso", "abs", "top1")

    for ep in range(epochs):
        model.train()
        schedule: list[tuple[int, torch.Tensor, int]] = []
        for si, (sl, bs) in enumerate(zip(tr_slabs, bucket_bs, strict=True)):
            idx_dev = dev if sl.on_gpu else torch.device("cpu")
            if tr_subset_idx is None:
                n_s = sl.n
                if n_s == 0:
                    continue
                perm = torch.randperm(n_s, device=idx_dev)
            else:
                sub = tr_subset_idx[si].to(idx_dev)
                n_s = int(sub.numel())
                if n_s == 0:
                    continue
                perm = sub.index_select(0, torch.randperm(n_s, device=idx_dev))
            for lo in range(0, n_s, bs):
                hi = min(lo + bs, n_s)
                chunk = perm[lo:hi]
                real_n = int(chunk.numel())
                if is_cuda and cfg.compile_model and tr_subset_idx is None and real_n < bs and n_s >= bs:
                    extra = perm[: bs - real_n]
                    chunk = torch.cat((chunk, extra), dim=0)
                schedule.append((si, chunk, real_n))
        order_s = rng.permutation(len(schedule))
        acc_t = torch.zeros(6, device=dev, dtype=torch.float32)
        n_b = 0

        for idx_s in order_s.tolist():
            si, chunk, real_n = schedule[idx_s]
            batch, t_t, a_t, _, w_t = tr_slabs[si].gather(chunk, dev)
            if real_n < w_t.shape[0]:
                w_t = w_t.clone()
                w_t[real_n:] = 0.0
            batch = _gpu_augment(batch, t_t, cfg.cand_drop_p, cfg.score_jitter, bag_cols_t)

            if step_a < warm_a:
                lr_s = float(step_a + 1) / float(warm_a)
            else:
                prog = float(step_a - warm_a) / float(max(tot_a - warm_a, 1))
                lr_s = cfg.min_lr_frac + 0.5 * (1.0 - cfg.min_lr_frac) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            for pg in opt_a.param_groups:
                pg["lr"] = eff_lr * lr_s

            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=use_amp):
                loss, st_t = step_fn(batch, t_t, a_t, w_t)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt_a)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(opt_a)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt_a.step()
            ema.update(min(eff_ema, 1.0 - 1.0 / float(step_a + 10)))
            acc_t += st_t
            step_a += 1
            n_b += 1

        if va_slabs is not None:
            acc_cpu = (acc_t / float(max(n_b, 1))).cpu().tolist()
            bak = ema.copy_to(model)
            va_m = _eval_slabs(model, va_slabs, dev, amp_dt, use_amp, cfg, alpha_bio=0.0)
            ema.restore(bak)
            rec = {
                "stage": "A",
                "epoch": ep + 1,
                "seconds": round(time.time() - t0, 1),
                **{f"tr_{k}": round(float(v), 4) for k, v in zip(stat_keys, acc_cpu, strict=True)},
                **{f"va_{k}": v for k, v in va_m.items()},
            }
            if log_fh is not None:
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
            print(json.dumps(rec), flush=True)
            sel_m = va_m["rr_spec_macro"]
            if sel_m > best_sel:
                best_sel = sel_m
                best_rr = va_m["rr_spec"]
                best_sd = ema.state_dict(model)

    if va_slabs is None:
        best_sd = ema.state_dict(model)
    model.load_state_dict(best_sd, strict=True)
    return model, best_sd, best_rr


def _fit_oof_temperature(
    scores: torch.Tensor,
    cand_valid: torch.Tensor,
    targets: torch.Tensor,
    is_absent: torch.Tensor,
) -> float:
    b_n, k_n = scores.shape
    dev = scores.device
    ar_b = torch.arange(b_n, device=dev)
    val = cand_valid.bool()
    t_safe = targets.clamp(min=0, max=max(k_n - 1, 0))
    t_val = (~is_absent) & (targets >= 0) & (targets < k_n) & val[ar_b, t_safe] & (val.sum(dim=-1) >= 2)
    if int(t_val.sum().item()) < 8:
        return 1.0
    s_v = scores[t_val].float()
    v_v = val[t_val]
    y_v = t_safe[t_val]
    neg = float("-inf")
    best_t = 1.0
    best_nll = float("inf")
    for t_cand in (0.5, 0.65, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5):
        lg = torch.where(v_v, s_v / float(t_cand), neg)
        nll = float(F.cross_entropy(lg, y_v, reduction="mean").item())
        if math.isfinite(nll) and nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    return best_t


def _eval_bio_head_batched(
    model: SpecMolFormerS2V6,
    cache: dict[str, torch.Tensor],
    bs: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_c = int(cache["s_spec"].shape[0])
    t_sp = model.bio_head.spectral_scale()
    if n_c == 0:
        return cache["s_spec"].clone(), torch.zeros_like(cache["s_spec"])
    db_parts: list[torch.Tensor] = []
    sj_parts: list[torch.Tensor] = []
    for lo in range(0, n_c, bs):
        hi = min(lo + bs, n_c)
        ss = cache["s_spec"][lo:hi]
        db = model.bio_head(
            cache["bio_prior"][lo:hi],
            ss,
            cache["top_expl"][lo:hi],
            cache["top_llgen"][lo:hi],
            cache["same_f"][lo:hi],
            cache["cand_valid"][lo:hi],
        )
        db_parts.append(db)
        sj_parts.append(t_sp * ss + db)
    return torch.cat(sj_parts, dim=0), torch.cat(db_parts, dim=0)


def _build_inner_oof_stage_a_cache(
    tr_slabs: list[S2V6BucketSlab],
    cand_active_mask: torch.Tensor,
    cfg: S2V6TrainConfig,
    dev: torch.device,
    amp_dt: torch.dtype,
    use_amp: bool,
) -> dict[str, torch.Tensor] | None:
    k_folds = int(cfg.stage_b_oof_folds)
    all_cl = np.unique(np.concatenate([sl.cluster.cpu().numpy() for sl in tr_slabs if sl.n > 0]))
    if len(all_cl) < 2:
        return None
    k_folds = min(k_folds, len(all_cl))
    rng = np.random.default_rng(cfg.seed + 101)
    rng.shuffle(all_cl)
    cl_to_fold = {int(c): int(i % k_folds) for i, c in enumerate(all_cl.tolist())}

    slab_folds: list[np.ndarray] = []
    for sl in tr_slabs:
        c_np = sl.cluster.cpu().numpy()
        slab_folds.append(np.array([cl_to_fold[int(c)] for c in c_np.tolist()], dtype=np.int64))

    oof_ep = max(8, (cfg.stage_a_epochs * 2) // 3)
    oof_caches: list[dict[str, torch.Tensor]] = []
    for f_i in range(k_folds):
        tr_sub = [
            torch.from_numpy(np.flatnonzero(sf != f_i).astype(np.int64))
            for sf in slab_folds
        ]
        va_sub = [
            torch.from_numpy(np.flatnonzero(sf == f_i).astype(np.int64))
            for sf in slab_folds
        ]
        if sum(int(x.numel()) for x in va_sub) == 0 or sum(int(x.numel()) for x in tr_sub) == 0:
            continue
        m_f, _, _ = _fit_stage_a_on_slabs(
            tr_slabs,
            None,
            cand_active_mask,
            cfg,
            dev,
            amp_dt,
            use_amp,
            epochs=oof_ep,
            seed_offset=1000 + f_i * 37,
            tr_subset_idx=tr_sub,
        )
        oof_caches.append(_cache_stage_a_outputs(m_f, tr_slabs, dev, amp_dt, use_amp, cfg, subset_idx=va_sub))
        del m_f
    return _concat_caches(oof_caches) if oof_caches else None


def train_s2v6(
    shard_paths: list[Path],
    run_dir: Path,
    cfg: S2V6TrainConfig,
) -> dict:
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "data/cache/inductor"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"schema": S2V6_SCHEMA, "train": cfg.record()}, indent=2) + "\n")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"
    amp_dt = casmi_device.amp_dtype(dev) if is_cuda else torch.float32
    use_amp = is_cuda and amp_dt in (torch.float16, torch.bfloat16)

    t0 = time.time()
    tr_slabs, va_slabs, all_meta, tr_idx, va_idx = build_bucket_slabs_from_shards(
        shard_paths, cfg.val_frac, cfg.seed, dev, amp_dt
    )
    target_folds = sorted({int(m["fold"]) for m in all_meta if "fold" in m})
    outer_held_vals = sorted({int(m["outer_held"]) for m in all_meta if "outer_held" in m})
    with torch.no_grad():
        c_max = torch.zeros(SpecMolFormerS2V6(cfg.model).cand_active_mask.shape[0], device=dev, dtype=torch.float32)
        for sl in tr_slabs:
            if sl.n > 0:
                cx_v = sl.cand_x.abs() * sl.cand_valid[..., None].to(sl.cand_x.dtype)
                c_max = torch.maximum(c_max, cx_v.amax(dim=(0, 1)).float().to(dev))
        cand_active_mask = (c_max > 1e-6).float()

    with open(run_dir / "train.jsonl", "a", encoding="utf-8") as log:
        model, _, best_rr_a = _fit_stage_a_on_slabs(
            tr_slabs,
            va_slabs,
            cand_active_mask,
            cfg,
            dev,
            amp_dt,
            use_amp,
            epochs=cfg.stage_a_epochs,
            seed_offset=0,
            log_fh=log,
            t0=t0,
        )
        va_cache = _cache_stage_a_outputs(model, va_slabs, dev, amp_dt, use_amp, cfg)

        use_inner_oof = int(cfg.stage_b_oof_folds) >= 2 and len(tr_idx) >= 120
        oof_cache = (
            _build_inner_oof_stage_a_cache(tr_slabs, cand_active_mask, cfg, dev, amp_dt, use_amp)
            if use_inner_oof
            else None
        )
        if oof_cache is not None:
            tr_cache = oof_cache
        else:
            use_inner_oof = False
            tr_cache = _cache_stage_a_outputs(model, tr_slabs, dev, amp_dt, use_amp, cfg)
        tr_slabs.clear()
        va_slabs.clear()
        if is_cuda:
            torch.cuda.empty_cache()

        model.freeze_stage_a()
        bio_params = [p for p in model.parameters() if p.requires_grad]
        opt_b = torch.optim.AdamW(bio_params, lr=cfg.stage_b_lr, weight_decay=2e-3, fused=is_cuda)
        bio_ema = _FastEMA(model.bio_head)
        best_sel_b = -1.0
        best_rr_b = 0.0
        best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        n_tr_c = int(tr_cache["s_spec"].shape[0])
        bs_b = min(256, max(32, n_tr_c // 24)) if is_cuda else max(32, int(cfg.batch_bags) or 32)
        n_va_c = int(va_cache["s_spec"].shape[0])
        va_abs_bce = (
            float(
                F.binary_cross_entropy_with_logits(
                    va_cache["absent_logit"], va_cache["is_absent"].float(), reduction="mean"
                ).item()
            )
            if n_va_c > 0
            else 0.0
        )
        va_rr_s_v, va_t1_s_v, va_pr_v = _gpu_rank_vec(
            va_cache["s_spec"], va_cache["cand_valid"], va_cache["target"], va_cache["is_absent"]
        )
        va_n_pres_int = int(va_pr_v.sum().item())
        va_rr_spec_val = round(float(va_rr_s_v[va_pr_v].mean().item()), 4) if va_n_pres_int > 0 else 0.0
        va_t1_spec_val = round(float(va_t1_s_v[va_pr_v].mean().item()), 4) if va_n_pres_int > 0 else 0.0

        for ep in range(cfg.stage_b_epochs):
            model.eval()
            model.bio_head.train()
            perm_b = torch.randperm(n_tr_c, device=dev)
            acc_b = torch.zeros(3, device=dev, dtype=torch.float32)
            n_b = 0
            for lo in range(0, n_tr_c, bs_b):
                loc = perm_b[lo : lo + bs_b]
                ss = tr_cache["s_spec"].index_select(0, loc)
                bp = tr_cache["bio_prior"].index_select(0, loc)
                cv = tr_cache["cand_valid"].index_select(0, loc)
                sf = tr_cache["same_f"].index_select(0, loc)
                te = tr_cache["top_expl"].index_select(0, loc)
                tl = tr_cache["top_llgen"].index_select(0, loc)
                tg = tr_cache["target"].index_select(0, loc)
                ia = tr_cache["is_absent"].index_select(0, loc)
                wb = tr_cache["weight_b"].index_select(0, loc)

                opt_b.zero_grad(set_to_none=True)
                t_sp = model.bio_head.spectral_scale()
                db = model.bio_head(bp, ss, te, tl, sf, cv)
                sj = t_sp * ss + db
                loss, st_b = _stage_b_loss_cached(sj, db, sf, cv, tg, ia, wb, cfg.margin_tau, cfg.bio_reg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bio_params, cfg.max_grad_norm)
                opt_b.step()
                bio_ema.update(0.95)
                acc_b += st_b
                n_b += 1

            acc_b_cpu = (acc_b / float(max(n_b, 1))).cpu().tolist()
            bak_b = bio_ema.copy_to(model.bio_head)
            with torch.inference_mode():
                sj_v, _ = _eval_bio_head_batched(model, va_cache, bs=256)
                rr_j_v, t1_j_v, _ = _gpu_rank_vec(
                    sj_v, va_cache["cand_valid"], va_cache["target"], va_cache["is_absent"]
                )
            va_rr_joint = round(float(rr_j_v[va_pr_v].mean().item()), 4) if va_n_pres_int > 0 else 0.0
            va_rr_joint_mac = round(_macro_cell_rr(rr_j_v, va_pr_v, va_cache["cell_id"]), 4) if va_n_pres_int > 0 else 0.0
            va_t1_joint = round(float(t1_j_v[va_pr_v].mean().item()), 4) if va_n_pres_int > 0 else 0.0
            rec = {
                "stage": "B",
                "epoch": ep + 1,
                "seconds": round(time.time() - t0, 1),
                "tr_loss": round(float(acc_b_cpu[0]), 4),
                "tr_ce": round(float(acc_b_cpu[1]), 4),
                "tr_top1": round(float(acc_b_cpu[2]), 4),
                "va_rr_spec": va_rr_spec_val,
                "va_t1_spec": va_t1_spec_val,
                "va_rr_joint": va_rr_joint,
                "va_rr_joint_macro": va_rr_joint_mac,
                "va_t1_joint": va_t1_joint,
                "va_abs_bce": round(va_abs_bce, 4),
                "va_n_pres": va_n_pres_int,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if va_rr_joint_mac > best_sel_b:
                best_sel_b = va_rr_joint_mac
                best_rr_b = va_rr_joint
                best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bio_ema.restore(bak_b)

    model.unfreeze_all()
    model.load_state_dict(best_b_sd, strict=True)
    with torch.inference_mode():
        sj_f, _ = _eval_bio_head_batched(model, va_cache, bs=256)
        cal_t = _fit_oof_temperature(sj_f, va_cache["cand_valid"], va_cache["target"], va_cache["is_absent"])
        model.cal_temp.fill_(float(cal_t))
        best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    cpu_sd = {k: v.detach().cpu() for k, v in best_b_sd.items()}
    summary = {
        "schema": S2V6_SCHEMA,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "target_folds": target_folds or None,
        "outer_held": outer_held_vals or None,
        "stage_b_inner_oof": bool(use_inner_oof),
        "cal_temp": round(float(cal_t), 4),
        "best_va_rr_spec": best_rr_a,
        "best_va_rr_joint": best_rr_b,
        "train_seconds": round(time.time() - t0, 1),
    }
    torch.save(
        {
            "schema": S2V6_SCHEMA,
            "config": cfg.record(),
            "model": cpu_sd,
            "ema": cpu_sd,
            "info": summary,
        },
        run_dir / "best.pt",
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=Path, nargs="+", required=True)
    ap.add_argument("--name", type=str, default="s2v6-pilot")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--batch-bags", type=int, default=0)
    ap.add_argument("--stage-a-epochs", type=int, default=24)
    ap.add_argument("--stage-b-epochs", type=int, default=16)
    ap.add_argument("--stage-b-oof-folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-peak-axial", action="store_true")
    ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--no-analog-cross", action="store_true")
    ap.add_argument("--no-topm-refine", action="store_true")
    a = ap.parse_args()
    m_cfg = S2V6Config(
        use_peak_axial=not a.no_peak_axial,
        use_scan=not a.no_scan,
        use_analog_cross=not a.no_analog_cross,
        use_topm_refine=not a.no_topm_refine,
    )
    cfg = S2V6TrainConfig(
        model=m_cfg,
        batch_bags=a.batch_bags,
        stage_a_epochs=a.stage_a_epochs,
        stage_b_epochs=a.stage_b_epochs,
        stage_b_oof_folds=a.stage_b_oof_folds,
        lr=a.lr,
        seed=a.seed,
        compile_model=not a.no_compile,
    )
    run_dir = a.out_dir or (RUNS / a.name)
    res = train_s2v6(a.shards, run_dir, cfg)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
