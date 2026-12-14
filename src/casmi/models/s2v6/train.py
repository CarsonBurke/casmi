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

from .model import D_BAG_REGIME, D_BIO_PRIOR, S2V6_SCHEMA, S2V6Config, SpecMolFormerS2V6
from .pack import S2V6BucketSlab, build_bucket_slabs_from_shards

RUNS = ROOT / "runs/s2v6_ranker"
_BAG_JITTER_COLS = (0, 1, 4, 5, 6, 7, 8)


@dataclass
class S2V6TrainConfig:
    model: S2V6Config = field(default_factory=S2V6Config)
    batch_bags: int = 0
    stage_a_epochs: int = 24
    stage_b_epochs: int = 12
    lr: float = 5e-4
    stage_b_lr: float = 5e-3
    weight_decay: float = 0.02
    warmup_frac: float = 0.08
    min_lr_frac: float = 0.05
    ema_decay: float = 0.995
    max_grad_norm: float = 1.0
    margin_weight: float = 0.0
    margin_tau: float = 1.5
    iso_weight: float = 0.25
    absent_weight: float = 0.35
    z_reg: float = 5e-4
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

    has_t = (targets >= 0) & (~is_absent)
    t_safe = targets.clamp(min=0, max=max(k_n - 1, 0))
    t_val = has_t & val[ar_b, t_safe] & (val.sum(dim=-1) >= 2)
    w_t = weights * t_val.float()
    w_den = w_t.sum().clamp(min=1e-6)

    s_m = torch.where(val, s_spec, neg)
    ce_full = F.cross_entropy(torch.where(t_val[:, None], s_m, torch.zeros_like(s_m)), t_safe, reduction="none")
    l_ce = (ce_full * w_t).sum() / w_den

    t_eye = F.one_hot(t_safe, k_n).bool()
    rivals = val & ~t_eye
    has_riv = rivals.any(dim=-1, keepdim=True)
    s_pos = s_spec[ar_b, t_safe][:, None]
    riv_lg = torch.where(rivals, s_spec.detach() / margin_tau, neg)
    p_riv = (
        torch.where(
            has_riv,
            F.softmax(torch.where(has_riv, riv_lg, torch.zeros_like(riv_lg)), dim=-1),
            torch.zeros_like(riv_lg),
        )
        * rivals.float()
    )
    p_riv = p_riv / p_riv.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    marg = (p_riv * F.softplus(-(s_pos - s_spec))).sum(dim=-1)
    l_marg = (marg * w_t).sum() / w_den

    t_same = (same_f[ar_b, t_safe] | t_eye) & val
    n_t_same = t_same.sum(dim=-1)
    n_val_b = val.sum(dim=-1)
    has_iso = t_val & (n_t_same >= 2) & (n_t_same < n_val_b)
    w_iso = weights * has_iso.float()
    s_iso_m = torch.where(t_same, s_spec, neg)
    ce_iso = F.cross_entropy(torch.where(has_iso[:, None], s_iso_m, torch.zeros_like(s_iso_m)), t_safe, reduction="none")
    l_iso = (ce_iso * w_iso).sum() / w_iso.sum().clamp(min=1e-6)

    l_z = ((s_spec * s_spec) * val.float()).sum() / val.float().sum().clamp(min=1.0)
    l_abs = F.binary_cross_entropy_with_logits(abs_lg, is_absent.float(), reduction="none")
    l_abs = (l_abs * weights).sum() / weights.sum().clamp(min=1e-6)

    loss = l_ce + margin_weight * l_marg + iso_weight * l_iso + absent_weight * l_abs + z_reg * l_z
    pred = s_m.argmax(dim=-1)
    top1 = ((pred == t_safe).float() * t_val.float()).sum() / t_val.float().sum().clamp(min=1.0)
    stats = torch.stack((loss.detach(), l_ce.detach(), l_marg.detach(), l_iso.detach(), l_abs.detach(), top1.detach()))
    return loss, stats


def _stage_b_loss_cached(
    s_j: torch.Tensor,
    delta_bio: torch.Tensor,
    cand_valid: torch.Tensor,
    targets: torch.Tensor,
    is_absent: torch.Tensor,
    weights: torch.Tensor,
    margin_tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    val = cand_valid.bool()
    b_n, k_n = s_j.shape
    dev = s_j.device
    ar_b = torch.arange(b_n, device=dev)
    neg = float("-inf")

    has_t = (targets >= 0) & (~is_absent)
    t_safe = targets.clamp(min=0, max=max(k_n - 1, 0))
    t_val = has_t & val[ar_b, t_safe] & (val.sum(dim=-1) >= 2)
    w_t = weights * t_val.float()
    w_den = w_t.sum().clamp(min=1e-6)

    s_m = torch.where(val, s_j, neg)
    ce = F.cross_entropy(torch.where(t_val[:, None], s_m, torch.zeros_like(s_m)), t_safe, reduction="none")
    l_ce = (ce * w_t).sum() / w_den

    t_eye = F.one_hot(t_safe, k_n).bool()
    rivals = val & ~t_eye
    has_riv = rivals.any(dim=-1, keepdim=True)
    s_pos = s_j[ar_b, t_safe][:, None]
    riv_lg = torch.where(rivals, s_j.detach() / margin_tau, neg)
    p_riv = (
        torch.where(
            has_riv,
            F.softmax(torch.where(has_riv, riv_lg, torch.zeros_like(riv_lg)), dim=-1),
            torch.zeros_like(riv_lg),
        )
        * rivals.float()
    )
    p_riv = p_riv / p_riv.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    marg = (p_riv * F.softplus(-(s_pos - s_j))).sum(dim=-1)
    l_marg = (marg * w_t).sum() / w_den

    l_reg = ((delta_bio * delta_bio) * val.float()).sum() / val.float().sum().clamp(min=1.0)
    loss = l_ce + 0.25 * l_marg + 2e-3 * l_reg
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
    loss, st = _stage_b_loss_cached(
        out["s_joint"].float(),
        out["delta_bio"].float(),
        batch["cand_valid"],
        targets,
        is_absent,
        weights,
        cfg.margin_tau,
    )
    vals = st.cpu().tolist()
    return loss, dict(zip(("loss", "ce", "top1"), vals, strict=True))


def _gpu_rank_sums(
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
    pf = pres.float()
    return (rr * pf).sum(), ((rank == 0).float() * pf).sum(), pf.sum()


def _bucket_batch_size(slab: S2V6BucketSlab, cfg: S2V6TrainConfig, is_cuda: bool) -> int:
    if cfg.batch_bags > 0:
        return int(cfg.batch_bags)
    if not is_cuda:
        return 32
    cells = max(slab.kb, 16) * max(slab.pb, 16)
    return max(64, min(512, 524_288 // cells))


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
    rr_s_sum = torch.zeros((), device=dev, dtype=torch.float32)
    t1_s_sum = torch.zeros((), device=dev, dtype=torch.float32)
    rr_j_sum = torch.zeros((), device=dev, dtype=torch.float32)
    t1_j_sum = torch.zeros((), device=dev, dtype=torch.float32)
    n_pres_sum = torch.zeros((), device=dev, dtype=torch.float32)
    abs_bce_sum = torch.zeros((), device=dev, dtype=torch.float32)
    n_tot = 0

    for sl in slabs:
        bs = max(_bucket_batch_size(sl, cfg, is_cuda) * 2, 64)
        idx_dev = dev if sl.on_gpu else torch.device("cpu")
        for lo in range(0, sl.n, bs):
            hi = min(lo + bs, sl.n)
            idx = torch.arange(lo, hi, device=idx_dev, dtype=torch.long)
            batch, tgt, is_abs, _, _ = sl.gather(idx, dev)
            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=use_amp):
                out = model(batch, alpha_bio=alpha_bio)
            rr_s, t1_s, np_s = _gpu_rank_sums(out["s_spec"], batch["cand_valid"], tgt, is_abs)
            rr_j, t1_j, _ = _gpu_rank_sums(out["s_joint"], batch["cand_valid"], tgt, is_abs)
            rr_s_sum += rr_s
            t1_s_sum += t1_s
            rr_j_sum += rr_j
            t1_j_sum += t1_j
            n_pres_sum += np_s
            abs_bce_sum += F.binary_cross_entropy_with_logits(
                out["absent_logit"].float(), is_abs.float(), reduction="sum"
            )
            n_tot += hi - lo

    n_p = float(n_pres_sum.item())
    den_p = max(n_p, 1.0)
    return {
        "rr_spec": round(float(rr_s_sum.item()) / den_p, 4) if n_p > 0 else 0.0,
        "t1_spec": round(float(t1_s_sum.item()) / den_p, 4) if n_p > 0 else 0.0,
        "rr_joint": round(float(rr_j_sum.item()) / den_p, 4) if n_p > 0 else 0.0,
        "t1_joint": round(float(t1_j_sum.item()) / den_p, 4) if n_p > 0 else 0.0,
        "abs_bce": round(float(abs_bce_sum.item()) / max(n_tot, 1), 4) if n_tot > 0 else 0.0,
        "n_pres": int(round(n_p)),
    }


@torch.inference_mode()
def _cache_stage_a_outputs(
    model: SpecMolFormerS2V6,
    slabs: list[S2V6BucketSlab],
    dev: torch.device,
    amp_dt: torch.dtype,
    use_amp: bool,
    cfg: S2V6TrainConfig,
) -> dict[str, torch.Tensor]:
    model.eval()
    is_cuda = dev.type == "cuda"
    n_tot = sum(s.n for s in slabs)
    k_max = max((s.kb for s in slabs), default=1)
    s_spec = torch.zeros((n_tot, k_max), device=dev, dtype=torch.float32)
    bio_prior = torch.zeros((n_tot, k_max, D_BIO_PRIOR), device=dev, dtype=torch.float32)
    cand_valid = torch.zeros((n_tot, k_max), device=dev, dtype=torch.bool)
    bag_regime = torch.zeros((n_tot, D_BAG_REGIME), device=dev, dtype=torch.float32)
    same_f = torch.zeros((n_tot, k_max, k_max), device=dev, dtype=torch.bool)
    top_expl = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
    top_llgen = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
    target = torch.full((n_tot,), -1, device=dev, dtype=torch.long)
    is_absent = torch.zeros((n_tot,), device=dev, dtype=torch.bool)
    weight_b = torch.ones((n_tot,), device=dev, dtype=torch.float32)
    absent_logit = torch.zeros((n_tot,), device=dev, dtype=torch.float32)

    off = 0
    for sl in slabs:
        bs = max(_bucket_batch_size(sl, cfg, is_cuda) * 2, 64)
        idx_dev = dev if sl.on_gpu else torch.device("cpu")
        for lo in range(0, sl.n, bs):
            hi = min(lo + bs, sl.n)
            m = hi - lo
            idx = torch.arange(lo, hi, device=idx_dev, dtype=torch.long)
            batch, tgt, is_abs, _, wb = sl.gather(idx, dev)
            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=use_amp):
                st = model.forward_stage_a(batch)
            s_spec[off : off + m, : sl.kb] = st["s_spec"].float()
            bio_prior[off : off + m, : sl.kb] = batch["bio_prior"].float()
            cand_valid[off : off + m, : sl.kb] = batch["cand_valid"]
            bag_regime[off : off + m] = batch["bag_regime"].float()
            same_f[off : off + m, : sl.kb, : sl.kb] = st["same_f"].bool()
            top_expl[off : off + m] = st["top_expl"].float()
            top_llgen[off : off + m] = st["top_llgen"].float()
            target[off : off + m] = tgt
            is_absent[off : off + m] = is_abs
            weight_b[off : off + m] = wb
            absent_logit[off : off + m] = st["absent_logit"].float()
            off += m
    return {
        "s_spec": s_spec,
        "bio_prior": bio_prior,
        "cand_valid": cand_valid,
        "bag_regime": bag_regime,
        "same_f": same_f,
        "top_expl": top_expl,
        "top_llgen": top_llgen,
        "target": target,
        "is_absent": is_absent,
        "weight_b": weight_b,
        "absent_logit": absent_logit,
    }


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
    tr_slabs, va_slabs, _, tr_idx, va_idx = build_bucket_slabs_from_shards(
        shard_paths, cfg.val_frac, cfg.seed, dev, amp_dt
    )
    model = SpecMolFormerS2V6(cfg.model).to(dev)
    with torch.no_grad():
        c_max = torch.zeros(model.cand_active_mask.shape[0], device=dev, dtype=torch.float32)
        for sl in tr_slabs:
            if sl.n > 0:
                cx_v = sl.cand_x.abs() * sl.cand_valid[..., None].to(sl.cand_x.dtype)
                c_max = torch.maximum(c_max, cx_v.amax(dim=(0, 1)).float().to(dev))
        model.cand_active_mask.copy_((c_max > 1e-6).float())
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
    if is_cuda and cfg.compile_model:
        lim = max(64, len(tr_slabs) * 4)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, lim)
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, lim)
        step_fn = torch.compile(_stage_a_fwd_loss, dynamic=False, fullgraph=True)

    bucket_bs = [_bucket_batch_size(sl, cfg, is_cuda) for sl in tr_slabs]
    n_tr_total = sum(sl.n for sl in tr_slabs)
    steps_per_ep = sum(max(1, (sl.n + bs - 1) // bs) for sl, bs in zip(tr_slabs, bucket_bs, strict=True))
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
    tot_a = max(1, cfg.stage_a_epochs * steps_per_ep)
    warm_a = max(1, int(tot_a * cfg.warmup_frac))

    rng = np.random.default_rng(cfg.seed + 17)
    best_rr_a = -1.0
    best_a_sd = ema.state_dict(model)
    step_a = 0
    stat_keys = ("loss", "ce", "marg", "iso", "abs", "top1")

    with open(run_dir / "train.jsonl", "a", encoding="utf-8") as log:
        for ep in range(cfg.stage_a_epochs):
            model.train()
            schedule: list[tuple[int, torch.Tensor, int]] = []
            for si, (sl, bs) in enumerate(zip(tr_slabs, bucket_bs, strict=True)):
                idx_dev = dev if sl.on_gpu else torch.device("cpu")
                perm = torch.randperm(sl.n, device=idx_dev)
                for lo in range(0, sl.n, bs):
                    hi = min(lo + bs, sl.n)
                    chunk = perm[lo:hi]
                    real_n = int(chunk.numel())
                    if is_cuda and cfg.compile_model and real_n < bs and sl.n >= bs:
                        extra = perm[: bs - real_n]
                        chunk = torch.cat((chunk, extra), dim=0)
                    schedule.append((si, chunk, real_n))
            order_s = rng.permutation(len(schedule))
            acc_t = torch.zeros(6, device=dev, dtype=torch.float32)
            n_b = 0

            for idx_s in order_s.tolist():
                si, chunk, real_n = schedule[idx_s]
                batch, t_t, a_t, w_t, _ = tr_slabs[si].gather(chunk, dev)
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
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if va_m["rr_spec"] > best_rr_a:
                best_rr_a = va_m["rr_spec"]
                best_a_sd = ema.state_dict(model)

        model.load_state_dict(best_a_sd, strict=True)
        ema.reset_from_model()
        tr_cache = _cache_stage_a_outputs(model, tr_slabs, dev, amp_dt, use_amp, cfg)
        va_cache = _cache_stage_a_outputs(model, va_slabs, dev, amp_dt, use_amp, cfg)

        model.freeze_stage_a()
        bio_params = [p for p in model.parameters() if p.requires_grad]
        opt_b = torch.optim.AdamW(bio_params, lr=cfg.stage_b_lr, weight_decay=1e-3, fused=is_cuda)
        bio_ema = _FastEMA(model.bio_head)
        best_rr_b = -1.0
        best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        n_tr_c = int(tr_cache["s_spec"].shape[0])
        bs_b = min(256, max(32, n_tr_c // 32)) if is_cuda else max(32, int(cfg.batch_bags) or 32)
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
        va_rr_s_t, va_t1_s_t, va_np_t = _gpu_rank_sums(
            va_cache["s_spec"], va_cache["cand_valid"], va_cache["target"], va_cache["is_absent"]
        )
        va_np_f = max(float(va_np_t.item()), 1.0)
        va_rr_spec_val = round(float(va_rr_s_t.item()) / va_np_f, 4) if float(va_np_t.item()) > 0 else 0.0
        va_t1_spec_val = round(float(va_t1_s_t.item()) / va_np_f, 4) if float(va_np_t.item()) > 0 else 0.0
        va_n_pres_int = int(round(float(va_np_t.item())))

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
                br = tr_cache["bag_regime"].index_select(0, loc)
                sf = tr_cache["same_f"].index_select(0, loc)
                te = tr_cache["top_expl"].index_select(0, loc)
                tl = tr_cache["top_llgen"].index_select(0, loc)
                tg = tr_cache["target"].index_select(0, loc)
                ia = tr_cache["is_absent"].index_select(0, loc)
                wb = tr_cache["weight_b"].index_select(0, loc)

                tau = 0.55 + 0.45 * torch.rand((ss.shape[0], 1), device=dev, dtype=ss.dtype)
                ss_j = ss * tau
                opt_b.zero_grad(set_to_none=True)
                db = model.bio_head(bp, ss_j, te, tl, br, sf, cv)
                sj = ss_j + db
                loss, st_b = _stage_b_loss_cached(sj, db, cv, tg, ia, wb, cfg.margin_tau)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bio_params, cfg.max_grad_norm)
                opt_b.step()
                bio_ema.update(0.95)
                acc_b += st_b
                n_b += 1

            acc_b_cpu = (acc_b / float(max(n_b, 1))).cpu().tolist()
            bak_b = bio_ema.copy_to(model.bio_head)
            with torch.inference_mode():
                db_v = model.bio_head(
                    va_cache["bio_prior"],
                    va_cache["s_spec"],
                    va_cache["top_expl"],
                    va_cache["top_llgen"],
                    va_cache["bag_regime"],
                    va_cache["same_f"],
                    va_cache["cand_valid"],
                )
                sj_v = va_cache["s_spec"] + db_v
                rr_j_t, t1_j_t, _ = _gpu_rank_sums(
                    sj_v, va_cache["cand_valid"], va_cache["target"], va_cache["is_absent"]
                )
            va_rr_joint = round(float(rr_j_t.item()) / va_np_f, 4) if va_n_pres_int > 0 else 0.0
            va_t1_joint = round(float(t1_j_t.item()) / va_np_f, 4) if va_n_pres_int > 0 else 0.0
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
                "va_t1_joint": va_t1_joint,
                "va_abs_bce": round(va_abs_bce, 4),
                "va_n_pres": va_n_pres_int,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if va_rr_joint > best_rr_b:
                best_rr_b = va_rr_joint
                best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bio_ema.restore(bak_b)

    model.unfreeze_all()
    model.load_state_dict(best_b_sd, strict=True)
    cpu_sd = {k: v.detach().cpu() for k, v in best_b_sd.items()}
    summary = {
        "schema": S2V6_SCHEMA,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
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
    ap.add_argument("--stage-b-epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-peak-axial", action="store_true")
    ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--no-analog-cross", action="store_true")
    a = ap.parse_args()
    m_cfg = S2V6Config(
        use_peak_axial=not a.no_peak_axial,
        use_scan=not a.no_scan,
        use_analog_cross=not a.no_analog_cross,
    )
    cfg = S2V6TrainConfig(
        model=m_cfg,
        batch_bags=a.batch_bags,
        stage_a_epochs=a.stage_a_epochs,
        stage_b_epochs=a.stage_b_epochs,
        lr=a.lr,
        seed=a.seed,
        compile_model=not a.no_compile,
    )
    run_dir = a.out_dir or (RUNS / a.name)
    res = train_s2v6(a.shards, run_dir, cfg)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
