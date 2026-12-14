from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi.core.chem import ELECTRON, ELEMENT_MASSES, PROTON
from casmi.core.device import amp_dtype, cuda_autocast
from casmi.core.spectra import AdductVocab
from casmi.models.writer.data import (
    DATA_ROOT,
    DEFAULT_DISTILL_DIR,
    DEFAULT_WRITER_CACHE,
    MEASURED_BUCKETS,
    SYNTH_BUCKETS,
    WRITER_DATA_SCHEMA,
    WRITER_DATA_SCHEMA_V2,
    BatchShape,
    Bucket,
    CrossfitWriterCorpus,
    WriterBatchDataset,
    build_eval_batches,
    make_buckets,
)
from casmi.models.writer.model import (
    FP_BITS,
    AnalogWriter,
    WriterConfig,
    alone_context_fields,
    context_fields,
    evidence_fields,
    fp_fields,
    teacher_sums,
)
from casmi.models.writer.vocab import Vocab
from casmi.nn.checkpoint import Checkpointer, save_atomic
from casmi.nn.cuda_graph import capture, compiled, eager, use_expandable_segments
from casmi.nn.optim import Muon
from casmi.nn.training import EMA, Waited, freeze_gc, lr_at, make_optimizers, set_lr_scale

FP_BANK_SPECS: tuple[tuple[str, int, int, float, float, float], ...] = (
    ("M2", 0, 2048, 0.20, 0.65, -4.7),
    ("M3", 2048, 6144, 0.18, 0.55, -5.1),
    ("AP", 6144, 8192, 0.55, 0.85, -3.7),
    ("TT", 8192, 9216, 0.20, 0.60, -4.2),
    ("c2_M3", 9216, 13312, 0.50, 0.80, -6.9),
    ("c2_AP", 13312, 15360, 0.55, 0.85, -4.5),
    ("c2_TT", 15360, 16384, 0.25, 0.65, -5.3),
)


@dataclass
class TrainRecipe:
    held: tuple[int, ...] = (0,)
    steps: int = 20_000
    lr: float = 3e-4
    min_lr_frac: float = 0.05
    weight_decay: float = 0.01
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    warmup: int = 300
    schedule: str = "wsd"
    decay: int = 3_000
    grad_clip: float = 1.0
    seed: int = 0
    ema_steps: int = 500
    eval_every: int = 500
    log_every: int = 100
    ckpt_minutes: float = 5.0
    minutes: float = 0.0
    workers: int = 4
    use_synth: bool = False
    use_np_prior: bool = False
    use_struct_nbrs: bool = False
    alone_ctx_p: float = 0.65
    hard_analog_curriculum: bool = False
    fp_drop_p: float = 0.50
    alone_fp_drop_p: float = 0.25
    alone_weight: float = -1.0
    fp_noise_mode: str = "correlated"
    init_ckpt: str = ""
    val_bag_ckpt: str = ""
    val_real_fp_npz: str = ""
    oof_fp_path: str = ""
    early_stop_patience: int = 0
    aug_rate: float = 0.5
    ce_drop_p: float = 0.15
    ctx_drop_p: float = 0.20
    random_smiles_p: float = 0.50
    compile_model: bool = True
    eval_queries: int = 256
    analog_idx_dir: str = ""
    analog_nbrs_dir: str = ""
    distill_dir: str = str(DEFAULT_DISTILL_DIR)
    cache_dir: str = str(DEFAULT_WRITER_CACHE)


@dataclass(frozen=True)
class _FpConst:
    shifts: torch.Tensor
    el_mass: torch.Tensor
    slot_idx: torch.Tensor
    bank_id: torch.Tensor
    base_bank_id: torch.Tensor
    local_pos: torch.Tensor
    bank_len: torch.Tensor
    neg_bias: torch.Tensor
    rec_lo: torch.Tensor
    rec_hi: torch.Tensor
    rec_span: torch.Tensor
    base_blen: torch.Tensor
    base_blen_max: torch.Tensor
    base_lo_len_l: torch.Tensor
    base_len_span: torch.Tensor
    base_len_span_max: torch.Tensor
    c2_blen: torch.Tensor
    c2_blen_max: torch.Tensor
    c2_lo_len_l: torch.Tensor
    c2_len_span: torch.Tensor
    c2_len_span_max: torch.Tensor
    block_to_bank: torch.Tensor


_FP_CONST_CACHE: dict[torch.device, _FpConst] = {}
_BYTE_WEIGHT_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _fp_const(device: torch.device) -> _FpConst:
    cached = _FP_CONST_CACHE.get(device)
    if cached is not None:
        return cached
    bank_id = torch.empty((FP_BITS,), device=device, dtype=torch.long)
    base_bank_id = torch.empty((FP_BITS,), device=device, dtype=torch.long)
    local_pos = torch.empty((FP_BITS,), device=device, dtype=torch.long)
    bank_len = torch.empty((FP_BITS,), device=device, dtype=torch.long)
    neg_bias = torch.empty((FP_BITS,), device=device, dtype=torch.float32)
    name_to_idx = {name: i for i, (name, *_) in enumerate(FP_BANK_SPECS)}
    rec_lo_list: list[float] = []
    rec_hi_list: list[float] = []
    base_blen_list: list[int] = []
    base_lo_list: list[int] = []
    base_span_list: list[int] = []
    c2_blen_list: list[int] = []
    c2_lo_list: list[int] = []
    c2_span_list: list[int] = []
    block_to_bank = torch.zeros((FP_BITS // 1024, len(FP_BANK_SPECS)), device=device, dtype=torch.float32)
    for bi, (name, lo, hi, rlo, rhi, nb) in enumerate(FP_BANK_SPECS):
        blen = hi - lo
        lo_len = max(1, blen // 32)
        hi_len = max(lo_len + 1, blen // 7)
        span = hi_len - lo_len
        rec_lo_list.append(float(rlo))
        rec_hi_list.append(float(rhi))
        bank_id[lo:hi] = bi
        base_i = name_to_idx[name[3:]] if name.startswith("c2_") else bi
        base_bank_id[lo:hi] = base_i
        local_pos[lo:hi] = torch.arange(blen, device=device, dtype=torch.long)
        bank_len[lo:hi] = blen
        neg_bias[lo:hi] = float(nb)
        if not name.startswith("c2_"):
            base_blen_list.append(blen)
            base_lo_list.append(lo_len)
            base_span_list.append(span)
            c2_blen_list.append(blen)
            c2_lo_list.append(0)
            c2_span_list.append(0)
        else:
            c2_blen_list.append(blen)
            c2_lo_list.append(lo_len)
            c2_span_list.append(span)
        b0 = lo // 1024
        b1 = hi // 1024
        block_to_bank[b0:b1, bi] = 1.0 / float(b1 - b0)
    rec_lo = torch.tensor(rec_lo_list, device=device, dtype=torch.float32)[None, :]
    rec_hi = torch.tensor(rec_hi_list, device=device, dtype=torch.float32)[None, :]
    base_blen_l = torch.tensor(base_blen_list, device=device, dtype=torch.long)[None, :]
    base_lo_l = torch.tensor(base_lo_list, device=device, dtype=torch.long)[None, :]
    base_span_l = torch.tensor(base_span_list, device=device, dtype=torch.long)[None, :]
    c2_blen_l = torch.tensor(c2_blen_list, device=device, dtype=torch.long)[None, :]
    c2_lo_l = torch.tensor(c2_lo_list, device=device, dtype=torch.long)[None, :]
    c2_span_l = torch.tensor(c2_span_list, device=device, dtype=torch.long)[None, :]
    const = _FpConst(
        shifts=torch.arange(8, device=device, dtype=torch.uint8),
        el_mass=torch.as_tensor(ELEMENT_MASSES, device=device, dtype=torch.float32),
        slot_idx=torch.arange(3, device=device, dtype=torch.long)[None, :],
        bank_id=bank_id,
        base_bank_id=base_bank_id,
        local_pos=local_pos,
        bank_len=bank_len,
        neg_bias=neg_bias[None, :],
        rec_lo=rec_lo,
        rec_hi=rec_hi,
        rec_span=rec_hi - rec_lo,
        base_blen=base_blen_l.float(),
        base_blen_max=(base_blen_l - 1).clamp_min(0),
        base_lo_len_l=base_lo_l,
        base_len_span=base_span_l.float(),
        base_len_span_max=(base_span_l - 1).clamp_min(0),
        c2_blen=c2_blen_l.float(),
        c2_blen_max=(c2_blen_l - 1).clamp_min(0),
        c2_lo_len_l=c2_lo_l,
        c2_len_span=c2_span_l.float(),
        c2_len_span_max=(c2_span_l - 1).clamp_min(0),
        block_to_bank=block_to_bank,
    )
    _FP_CONST_CACHE[device] = const
    return const


def _byte_weights(device: torch.device, n_bytes: int) -> torch.Tensor:
    key = (device, n_bytes)
    w = _BYTE_WEIGHT_CACHE.get(key)
    if w is None:
        w = torch.arange(1, n_bytes + 1, device=device, dtype=torch.int64)
        _BYTE_WEIGHT_CACHE[key] = w
    return w


def unpack_fp_bits(fp_bits_u8: torch.Tensor) -> torch.Tensor:
    shifts = _fp_const(fp_bits_u8.device).shifts
    return ((fp_bits_u8[..., None] >> shifts) & 1).flatten(-2).float()


def _apply_fp_dropout(
    fp_bits_u8: torch.Tensor,
    *,
    queries: int | None,
    fp_drop_p: float,
    alone_fp_drop_p: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    dev = fp_bits_u8.device
    b = int(fp_bits_u8.shape[0])
    has_bits = fp_bits_u8.any(dim=-1).bool()
    if fp_drop_p <= 0.0 and alone_fp_drop_p <= 0.0:
        return has_bits
    q_n = b if queries is None else max(0, min(int(queries), b))
    row_idx = torch.arange(b, device=dev, dtype=torch.long)
    drop_p = torch.where(row_idx < q_n, float(fp_drop_p), float(alone_fp_drop_p))
    keep = torch.rand((b,), device=dev, dtype=torch.float32, generator=generator) >= drop_p
    return has_bits & keep


def sample_noisy_fp_probs(
    fp_bits_u8: torch.Tensor,
    *,
    queries: int | None = None,
    fp_drop_p: float = 0.15,
    alone_fp_drop_p: float = 0.05,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = fp_bits_u8.device
    y = unpack_fp_bits(fp_bits_u8)
    b, d = y.shape
    q = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(0.25, 1.0, generator=generator)
    g = torch.randn((b, d), device=dev, dtype=torch.float32, generator=generator)
    u = torch.rand((b, d), device=dev, dtype=torch.float32, generator=generator)
    p_fn = 0.50 - 0.34 * q
    z_pos = torch.where(u < p_fn, -3.5 + 1.2 * g, 2.4 * q + 1.8 * g)
    fp_rate = 0.017 - 0.012 * q
    z_neg = torch.where(u < fp_rate, -0.1 + 1.4 * g, -4.7 + 1.3 * g)
    p_hat = torch.sigmoid(torch.where(y > 0.5, z_pos, z_neg))
    valid = _apply_fp_dropout(
        fp_bits_u8,
        queries=queries,
        fp_drop_p=fp_drop_p,
        alone_fp_drop_p=alone_fp_drop_p,
        generator=generator,
    )
    return p_hat, valid


def _chunk_drop_mask(
    b: int,
    length: int,
    device: torch.device,
    generator: torch.Generator | None,
    *,
    n_spans: int = 2,
) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.long)[None, :]
    keep = torch.ones((b, length), device=device, dtype=torch.bool)
    lo_len = max(1, length // 32)
    hi_len = max(lo_len + 1, length // 7)
    for _ in range(n_spans):
        s_start = torch.randint(0, length, (b, 1), device=device, generator=generator)
        s_len = torch.randint(lo_len, hi_len, (b, 1), device=device, generator=generator)
        dist = (pos - s_start) % length
        keep &= dist >= s_len
    return keep


def _sample_correlated_fp_impl(
    fp_bits_u8: torch.Tensor,
    c: _FpConst,
    byte_weights: torch.Tensor,
    *,
    formula: torch.Tensor | None,
    ctx_fp_bits_u8: torch.Tensor | None,
    queries: int | None,
    fp_drop_p: float,
    alone_fp_drop_p: float,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = fp_bits_u8.device
    y = ((fp_bits_u8[..., None] >> c.shifts) & 1).flatten(-2).float()
    b, d = y.shape
    if b == 0:
        return y, torch.zeros((0,), device=dev, dtype=torch.bool)

    if b > 1:
        row_idx = torch.arange(b, device=dev, dtype=torch.long)
        fp_sig = (fp_bits_u8.to(torch.int64) * byte_weights).sum(dim=-1)
        same_fp = fp_sig[:, None] == fp_sig[None, :]
        has_diff = (~same_fp).any(dim=-1)
        if formula is not None and formula.shape[0] == b:
            masses = (formula.to(device=dev, dtype=torch.float32) * c.el_mass).sum(dim=-1)
            diff = (masses[:, None] - masses[None, :]).abs()
            diag = row_idx[:, None] == row_idx[None, :]
            diff = diff.masked_fill((same_fp & has_diff[:, None]) | diag, float("inf"))
            pool_k = min(b - 1, 16)
            near_idx = torch.topk(diff, k=pool_k, dim=-1, largest=False).indices
            tight_k = min(pool_k, 6)
            pick0 = torch.randint(0, tight_k, (b,), device=dev, generator=generator)
            pick1 = torch.randint(0, pool_k, (b,), device=dev, generator=generator)
            c0 = near_idx[row_idx, pick0]
            c1 = near_idx[row_idx, pick1]
            c2 = (row_idx + torch.randint(1, b, (b,), device=dev, generator=generator)) % b
            conf_idx = torch.stack([c0, c1, c2], dim=1)
        else:
            offs = torch.randint(1, b, (b, 3), device=dev, generator=generator)
            conf_idx = (row_idx[:, None] + offs) % b
        y_conf = y[conf_idx]
    else:
        shifts = torch.randint(1, max(2, d), (3,), device=dev, generator=generator).tolist()
        y_conf = torch.stack([torch.roll(y[0], shifts=int(s), dims=0) for s in shifts], dim=0)[None]

    if ctx_fp_bits_u8 is not None and ctx_fp_bits_u8.numel() > 0:
        ctx_y = (
            ((ctx_fp_bits_u8.to(dev)[..., None] >> c.shifts) & 1).flatten(-2).float()
            if ctx_fp_bits_u8.dtype == torch.uint8
            else ctx_fp_bits_u8.to(device=dev, dtype=torch.float32)
        )
        if ctx_y.ndim == 3 and ctx_y.shape[-1] == d:
            n_c = min(b, int(ctx_y.shape[0]))
            k_use = min(3, int(ctx_y.shape[1]))
            ctx_has = ctx_y[:n_c, :k_use].any(dim=-1)
            y_conf[:n_c, :k_use] = torch.where(ctx_has[..., None], ctx_y[:n_c, :k_use], y_conf[:n_c, :k_use])

    w_true = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(0.35, 0.80, generator=generator)
    n_conf = torch.randint(1, 4, (b, 1), device=dev, generator=generator)
    slot_mask = (c.slot_idx < n_conf).float()
    raw_w = torch.empty((b, 3), device=dev, dtype=torch.float32).uniform_(0.15, 1.0, generator=generator) * slot_mask
    conf_w = (1.0 - w_true) * (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6))
    y_mix = (w_true * y + (conf_w[:, :, None] * y_conf).sum(dim=1)).clamp(0.0, 1.0)

    q = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(0.0, 1.0, generator=generator)
    bias_jit = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(-0.30, 0.30, generator=generator)
    if d == FP_BITS:
        u_b = torch.rand((b, len(FP_BANK_SPECS)), device=dev, dtype=torch.float32, generator=generator)
        rec = (c.rec_lo + c.rec_span * (0.70 * q + 0.30 * u_b)).clamp(c.rec_lo, c.rec_hi)
        u_base = torch.rand((4, b, 4), device=dev, dtype=torch.float32, generator=generator)
        s0 = torch.minimum((u_base[0] * c.base_blen).to(torch.long), c.base_blen_max)
        l0 = c.base_lo_len_l + torch.minimum((u_base[1] * c.base_len_span).to(torch.long), c.base_len_span_max)
        s1 = torch.minimum((u_base[2] * c.base_blen).to(torch.long), c.base_blen_max)
        l1 = c.base_lo_len_l + torch.minimum((u_base[3] * c.base_len_span).to(torch.long), c.base_len_span_max)
        u_c2 = torch.rand((2, b, len(FP_BANK_SPECS)), device=dev, dtype=torch.float32, generator=generator)
        s2 = torch.minimum((u_c2[0] * c.c2_blen).to(torch.long), c.c2_blen_max)
        l2 = c.c2_lo_len_l + torch.minimum((u_c2[1] * c.c2_len_span).to(torch.long), c.c2_len_span_max)
        dist0 = (c.local_pos - s0[:, c.base_bank_id]) % c.bank_len
        dist1 = (c.local_pos - s1[:, c.base_bank_id]) % c.bank_len
        dist2 = (c.local_pos - s2[:, c.bank_id]) % c.bank_len
        ck = (dist0 >= l0[:, c.base_bank_id]) & (dist1 >= l1[:, c.base_bank_id]) & (dist2 >= l2[:, c.bank_id])
        ck_rate = (ck.view(b, FP_BITS // 1024, 1024).float().mean(dim=-1) @ c.block_to_bank).clamp(min=0.25)
        p_bit = (rec / ck_rate).clamp(0.05, 0.99)
        bit_keep = torch.rand((b, d), device=dev, dtype=torch.float32, generator=generator) < p_bit[:, c.bank_id]
        keep_mask = (ck & bit_keep).float()
        bias = c.neg_bias + bias_jit
    else:
        u_b = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(0.0, 1.0, generator=generator)
        rec = (0.25 + 0.45 * (0.70 * q + 0.30 * u_b)).clamp(0.25, 0.70)
        ck = _chunk_drop_mask(b, d, dev, generator, n_spans=2)
        ck_rate = ck.float().mean(dim=-1, keepdim=True).clamp(min=0.25)
        p_bit = (rec / ck_rate).clamp(0.05, 0.99)
        bit_keep = torch.rand((b, d), device=dev, dtype=torch.float32, generator=generator) < p_bit
        keep_mask = (ck & bit_keep).float()
        bias = torch.full((b, d), -4.6, device=dev, dtype=torch.float32) + bias_jit

    y_eff = y_mix * keep_mask
    top_logit = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(2.2, 3.8, generator=generator)
    bias_cal = bias - 1.4
    slope = (top_logit - bias_cal).clamp(min=2.0)
    noise_std = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(1.05, 1.55, generator=generator)
    g = torch.randn((b, d), device=dev, dtype=torch.float32, generator=generator)
    logits = bias_cal + slope * torch.pow(y_eff.clamp(0.0, 1.0), 0.62) + noise_std * g
    conf_any = (y_conf.amax(dim=1) > 0.5) & (y < 0.5)
    fp_spike_p = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(0.015, 0.045, generator=generator)
    fp_spike = conf_any & (torch.rand((b, d), device=dev, dtype=torch.float32, generator=generator) < fp_spike_p)
    spike_logits = torch.empty((b, d), device=dev, dtype=torch.float32).uniform_(1.2, 3.6, generator=generator)
    logits = torch.where(fp_spike, torch.maximum(logits, spike_logits), logits)
    p_hat = torch.sigmoid(logits)
    valid = _apply_fp_dropout(
        fp_bits_u8,
        queries=queries,
        fp_drop_p=fp_drop_p,
        alone_fp_drop_p=alone_fp_drop_p,
        generator=generator,
    )
    return p_hat, valid


def sample_correlated_fp_probs(
    fp_bits_u8: torch.Tensor,
    *,
    formula: torch.Tensor | None = None,
    ctx_fp_bits_u8: torch.Tensor | None = None,
    queries: int | None = None,
    fp_drop_p: float = 0.50,
    alone_fp_drop_p: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = fp_bits_u8.device
    c = _fp_const(dev)
    bw = _byte_weights(dev, int(fp_bits_u8.shape[1]))
    return _sample_correlated_fp_impl(
        fp_bits_u8,
        c,
        bw,
        formula=formula,
        ctx_fp_bits_u8=ctx_fp_bits_u8,
        queries=queries,
        fp_drop_p=fp_drop_p,
        alone_fp_drop_p=alone_fp_drop_p,
        generator=generator,
    )


def _split_views(v: dict[str, torch.Tensor], config: WriterConfig) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    ev_keys = (
        *evidence_fields(config),
        *context_fields(config),
        *alone_context_fields(config),
        *fp_fields(config),
        "c_fp256",
        "alone_c_fp256",
        "q_oof_fp",
    )
    ev = {k: v[k] for k in ev_keys if k in v}
    return v["tokens"], v["formula"], ev


def _fill_db_seed_fp_feats(
    c_feat: torch.Tensor,
    c_fp256: torch.Tensor,
    fp_probs: torch.Tensor,
    fp_valid: torch.Tensor,
) -> torch.Tensor:
    if c_feat.shape[-1] < 6 or fp_probs.shape[-1] < 2048:
        return c_feat
    q_m2 = fp_probs[:, :2048].float()
    s_m2 = unpack_fp_bits(c_fp256)
    dot = (q_m2[:, None, :] * s_m2).sum(dim=-1)
    q_norm = q_m2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    s_sum = s_m2.sum(dim=-1)
    s_norm = s_sum.sqrt().clamp(min=1e-6)
    q_sum = q_m2.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    fp_cos = (dot / (q_norm * s_norm)).clamp(0.0, 1.0)
    fp_prec = (dot / s_sum.clamp(min=1.0)).clamp(0.0, 1.0)
    fp_rec = (dot / q_sum).clamp(0.0, 1.0)
    active = (c_feat[..., 5] > 0.5) & (s_sum > 0.5) & fp_valid.to(torch.bool)[:, None]
    new_012 = torch.stack([fp_cos, fp_prec, fp_rec], dim=-1).to(c_feat.dtype)
    upd_012 = torch.where(active[..., None], new_012, c_feat[..., :3])
    return torch.cat([upd_012, c_feat[..., 3:]], dim=-1)


def _apply_db_seed_fp_evidence(ev: dict[str, torch.Tensor]) -> None:
    c_fp256 = ev.pop("c_fp256", None)
    alone_fp256 = ev.pop("alone_c_fp256", None)
    fp_probs = ev.get("fp_probs")
    fp_valid = ev.get("fp_valid")
    if fp_probs is None or fp_valid is None:
        return
    if c_fp256 is not None and "c_feat" in ev:
        q_n = int(ev["c_feat"].shape[0])
        ev["c_feat"] = _fill_db_seed_fp_feats(ev["c_feat"], c_fp256, fp_probs[:q_n], fp_valid[:q_n])
    if alone_fp256 is not None and "alone_c_feat" in ev:
        q_n = int(ev["p_slot"].shape[0]) if "p_slot" in ev else 0
        ev["alone_c_feat"] = _fill_db_seed_fp_feats(ev["alone_c_feat"], alone_fp256, fp_probs[q_n:], fp_valid[q_n:])


def _attach_fp_evidence(
    ev: dict[str, torch.Tensor],
    config: WriterConfig,
    *,
    use_fp: bool,
    fp_drop_p: float,
    alone_fp_drop_p: float,
    fp_noise_mode: str = "correlated",
    formula: torch.Tensor | None = None,
    ctx_fp_bits_u8: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    correlated_fn: Callable[[torch.Tensor, torch.Tensor | None, int], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    if not config.fp_cond:
        ev.pop("c_fp256", None)
        ev.pop("alone_c_fp256", None)
        ev.pop("q_oof_fp", None)
        return ev
    fp_bits = ev.pop("fp_bits", None)
    q_oof_u8 = ev.pop("q_oof_fp", None)
    if not use_fp or fp_bits is None:
        n = int(fp_bits.shape[0]) if fp_bits is not None else int(ev["p_slot"].shape[0])
        dev = fp_bits.device if fp_bits is not None else ev["p_slot"].device
        ev["fp_probs"] = torch.zeros((n, config.fp_bits), device=dev, dtype=torch.float32)
        ev["fp_valid"] = torch.zeros((n,), device=dev, dtype=torch.bool)
        _apply_db_seed_fp_evidence(ev)
        return ev
    q_n = int(ev["p_slot"].shape[0]) if "p_slot" in ev else int(fp_bits.shape[0])
    if q_oof_u8 is not None and int(q_oof_u8.shape[0]) > 0:
        n_oof = int(q_oof_u8.shape[0])
        dev = fp_bits.device
        p_q_raw = (q_oof_u8.to(device=dev, dtype=torch.float32) / 255.0).clamp(1e-4, 1.0 - 1e-4)
        l_q = torch.logit(p_q_raw)
        t_jit = torch.empty((n_oof, 1), device=dev, dtype=torch.float32).uniform_(0.88, 1.12, generator=generator)
        b_jit = torch.empty((n_oof, 1), device=dev, dtype=torch.float32).uniform_(-0.15, 0.15, generator=generator)
        p_q = torch.sigmoid(l_q * t_jit + b_jit)
        if int(fp_bits.shape[0]) > n_oof:
            rem_bits = fp_bits[n_oof:]
            rem_f = formula[n_oof:] if (formula is not None and int(formula.shape[0]) == int(fp_bits.shape[0])) else None
            p_rem, _ = sample_correlated_fp_probs(
                rem_bits,
                formula=rem_f,
                ctx_fp_bits_u8=None,
                queries=max(0, q_n - n_oof),
                fp_drop_p=0.0,
                alone_fp_drop_p=0.0,
                generator=generator,
            )
            fp_probs = torch.cat([p_q, p_rem], dim=0)
        else:
            fp_probs = p_q
        fp_valid = _apply_fp_dropout(
            fp_bits,
            queries=q_n,
            fp_drop_p=fp_drop_p,
            alone_fp_drop_p=alone_fp_drop_p,
            generator=generator,
        )
    elif fp_noise_mode == "iid":
        fp_probs, fp_valid = sample_noisy_fp_probs(
            fp_bits,
            queries=q_n,
            fp_drop_p=fp_drop_p,
            alone_fp_drop_p=alone_fp_drop_p,
            generator=generator,
        )
    elif fp_noise_mode == "correlated":
        if correlated_fn is not None and ctx_fp_bits_u8 is None and generator is None:
            fp_probs, fp_valid = correlated_fn(fp_bits, formula, q_n)
        else:
            fp_probs, fp_valid = sample_correlated_fp_probs(
                fp_bits,
                formula=formula,
                ctx_fp_bits_u8=ctx_fp_bits_u8,
                queries=q_n,
                fp_drop_p=fp_drop_p,
                alone_fp_drop_p=alone_fp_drop_p,
                generator=generator,
            )
    else:
        raise ValueError(f"unknown fp_noise_mode {fp_noise_mode!r}")
    ev["fp_probs"] = fp_probs
    ev["fp_valid"] = fp_valid
    _apply_db_seed_fp_evidence(ev)
    return ev


def load_init_checkpoint(
    model: AnalogWriter,
    init_ckpt: Path | str,
    device: torch.device,
    *,
    vocab: Vocab | None = None,
) -> dict[str, object]:
    saved = torch.load(Path(init_ckpt), map_location="cpu", weights_only=False)
    if vocab is not None and "vocab" in saved and tuple(saved["vocab"]) != tuple(vocab.tokens):
        raise ValueError("init_ckpt vocab does not match model vocab")
    src_state = saved.get("ema_model") if saved.get("ema_model") is not None else saved["model"]
    incompat = model.load_state_dict(src_state, strict=False)
    if incompat.unexpected_keys:
        raise ValueError(f"init_ckpt has unexpected keys: {list(incompat.unexpected_keys)}")
    model.to(device)
    return {
        "init_ckpt": str(init_ckpt),
        "loaded_keys": len(src_state),
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
    }


def _eval_pick_indices(n_held: int, max_queries: int, seed: int) -> np.ndarray:
    if n_held <= 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    pick = rng.choice(n_held, size=min(max_queries, n_held), replace=False)
    pick.sort()
    return pick


def _chunk_real_fp_batches(
    probs: np.ndarray,
    valid: np.ndarray,
    batch_size: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(probs), batch_size):
        out.append(
            (
                torch.from_numpy(np.ascontiguousarray(probs[start : start + batch_size], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(valid[start : start + batch_size], dtype=np.bool_)),
            )
        )
    return out


def load_val_real_fp_npz(
    npz_path: Path | str,
    corpus: CrossfitWriterCorpus,
    pick: np.ndarray,
    *,
    fp_bits: int = FP_BITS,
    batch_size: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if len(pick) == 0:
        return []
    with np.load(Path(npz_path), allow_pickle=False) as z:
        p_key = "fp_probs" if "fp_probs" in z.files else "probs"
        if p_key not in z.files:
            raise ValueError(f"{npz_path} must contain 'fp_probs' or 'probs'")
        raw_p = np.asarray(z[p_key], dtype=np.float32)
        if raw_p.ndim != 2 or raw_p.shape[1] != fp_bits:
            raise ValueError(f"expected real fp shape (*, {fp_bits}), got {raw_p.shape}")
        if "mol_id" in z.files:
            mids = np.asarray(z["mol_id"], dtype=np.int64).tolist()
            mid_to_row = {int(m): idx for idx, m in enumerate(mids)}
            probs = np.zeros((len(pick), fp_bits), dtype=np.float32)
            valid = np.zeros((len(pick),), dtype=np.bool_)
            for i, hi in enumerate(pick.tolist()):
                row_i = mid_to_row.get(int(corpus.held_mols[hi]))
                if row_i is not None:
                    probs[i] = raw_p[row_i]
                    valid[i] = True
        elif raw_p.shape[0] == len(pick):
            probs = raw_p.copy()
            valid = (
                np.asarray(z["fp_valid"], dtype=np.bool_).copy()
                if "fp_valid" in z.files
                else np.ones((len(pick),), dtype=np.bool_)
            )
        else:
            raise ValueError(f"{npz_path} rows ({raw_p.shape[0]}) do not match eval pick ({len(pick)})")
    probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return _chunk_real_fp_batches(probs, valid, batch_size=batch_size)


@torch.inference_mode()
def precompute_val_real_fp_batches(
    corpus: CrossfitWriterCorpus,
    bag_ckpt: Path | str,
    pick: np.ndarray,
    device: torch.device,
    *,
    fp_bits: int = FP_BITS,
    batch_size: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if len(pick) == 0:
        return []
    bag_serve = importlib.import_module("casmi.models.inverse.bag.serve")
    bag_smi_score = importlib.import_module("casmi.models.inverse.bag.smiles_score")
    bag_spectra_mod = importlib.import_module("casmi.models.inverse.bag.spectra")
    max_scans = int(bag_spectra_mod.MAX_SCANS)

    bag_model, _, bag_adduct_names, _ = bag_serve.load_bag_checkpoint(Path(bag_ckpt), device)
    try:
        n_q = len(pick)
        used_rows: list[int] = []
        raw_scan_lists: list[list[int]] = []
        masses = np.zeros(n_q, dtype=np.float64)
        for i, hi in enumerate(pick.tolist()):
            mol_id = int(corpus.held_mols[hi])
            if hasattr(corpus, "mol_mass"):
                masses[i] = float(corpus.mol_mass[mol_id])
            else:
                masses[i] = float(np.asarray(corpus.mol_formula[mol_id], dtype=np.float64) @ ELEMENT_MASSES)
            s_arr = np.asarray(corpus.held_scans[hi], dtype=np.int64)[:max_scans]
            s_list = [int(x) for x in s_arr.tolist() if int(x) >= 0]
            raw_scan_lists.append(s_list)
            used_rows.extend(s_list)

        uniq_rows = np.unique(np.asarray(used_rows, dtype=np.int64)) if used_rows else np.zeros(0, dtype=np.int64)
        row_remap = {int(r): j for j, r in enumerate(uniq_rows.tolist())}
        scans_local = np.full((n_q, max_scans), -1, dtype=np.int32)
        for i, s_list in enumerate(raw_scan_lists):
            for k, r in enumerate(s_list[:max_scans]):
                scans_local[i, k] = row_remap[r]

        pk = corpus.pk
        m_u = len(uniq_rows)
        bag_vocab = AdductVocab(list(bag_adduct_names))
        corp_names = list(corpus.adduct_vocab.names)
        raw_add = np.asarray(pk["adduct"][uniq_rows], dtype=np.int64) if m_u else np.zeros(0, dtype=np.int64)
        if corp_names != list(bag_adduct_names) and m_u:
            ad_lut = np.array(
                [bag_vocab.index.get(nm, bag_vocab.index.get("[M+H]+", 0)) for nm in corp_names],
                dtype=np.int64,
            )
            add_arr = ad_lut[np.clip(raw_add, 0, len(ad_lut) - 1)]
        else:
            add_arr = raw_add

        deltas = np.stack(
            [
                np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
                for c, m in zip(bag_vocab.charge.tolist(), bag_vocab.carrier_mass.tolist(), strict=True)
            ]
        )
        charge = np.maximum(np.abs(bag_vocab.charge), 1).astype(np.int64)
        raw_iso_table = None
        if bool(getattr(bag_model.cfg, "raw_iso_m2", False)) and "row_of" in pk:
            side_p = bag_spectra_mod.ISO_SIDECAR_PATH
            if not side_p.is_file():
                alt_p = DATA_ROOT / "data/corpus/precursor_iso_sidecar_v1.npy"
                if alt_p.is_file():
                    side_p = alt_p
            if side_p.is_file():
                row_of = np.asarray(pk["row_of"])
                side = np.load(side_p, mmap_mode="r")
                if len(side) == len(row_of):
                    raw_iso_table = np.zeros((m_u, 6), dtype=np.float32)
                    wanted_set = set(uniq_rows.tolist())
                    hits = np.flatnonzero(np.isin(row_of, uniq_rows))
                    for orig_i in hits.tolist():
                        pr = int(row_of[orig_i])
                        if pr in wanted_set:
                            raw_iso_table[row_remap[pr]] = side[orig_i].astype(np.float32)

        compact_spectra = SimpleNamespace(
            mz=np.asarray(pk["mz"][uniq_rows], dtype=np.float32) if m_u else np.zeros((0, 1), dtype=np.float32),
            inten=np.asarray(pk["inten"][uniq_rows], dtype=np.float32) if m_u else np.zeros((0, 1), dtype=np.float32),
            count=np.asarray(pk["count"][uniq_rows], dtype=np.int64) if m_u else np.zeros(0, dtype=np.int64),
            precursor=np.asarray(pk["precursor"][uniq_rows], dtype=np.float64) if m_u else np.zeros(0, dtype=np.float64),
            adduct=add_arr,
            ce=np.asarray(pk["ce"][uniq_rows], dtype=np.float32) if m_u else np.zeros((0, 3), dtype=np.float32),
            has_ce=np.asarray(pk["has_ce"][uniq_rows], dtype=np.bool_) if m_u else np.zeros(0, dtype=np.bool_),
            names=list(bag_adduct_names),
            deltas=deltas,
            charge=charge,
            raw_iso_table=raw_iso_table,
        )
        dummy_mem = bag_smi_score.InMemoryMolecules.from_smiles(["CCO"], workers=1, need_graphs=False)
        eng = bag_serve.ServeEngine(
            bag_model,
            dummy_mem,
            compact_spectra,
            device,
            eval_units=min(64, max(n_q, 1)),
            eval_rows=min(64, max(n_q, 4)),
        )
        try:
            u = eng.encode_units(scans_local, masses)
        finally:
            eng.pool.shutdown(wait=True)
        logits = u.get("bits", u.get("bit_query"))
        if logits is None:
            raise ValueError(f"bag checkpoint {bag_ckpt} did not emit 'bits' or 'bit_query'")
        probs = torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32, copy=False)
        if probs.shape[1] != fp_bits:
            raise ValueError(f"bag checkpoint {bag_ckpt} emitted {probs.shape[1]} bits, expected {fp_bits}")
        valid = np.ones((n_q,), dtype=np.bool_)
        return _chunk_real_fp_batches(probs, valid, batch_size=batch_size)
    finally:
        del bag_model
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _batch_nll(
    model: AnalogWriter,
    tokens: torch.Tensor,
    formula: torch.Tensor,
    ev: dict[str, torch.Tensor],
    pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(tokens[:, :-1], formula, ev)
    sums = teacher_sums(logits, tokens[:, 1:].long(), pad)
    total_nll = sums[:, 0].sum()
    total_tok = sums[:, 1].sum().clamp(min=1.0)
    return total_nll / total_tok, sums


@torch.inference_mode()
def evaluate_nll(
    model: AnalogWriter,
    eval_batches: list[tuple[Bucket, torch.Tensor]],
    config: WriterConfig,
    device: torch.device,
    dtype: torch.dtype | None,
    *,
    use_fp: bool = False,
    fp_seed: int = 20261214,
    fp_noise_mode: str = "correlated",
    real_fp_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    forward_fn: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> float:
    if not eval_batches:
        return float("nan")
    was_training = model.training
    model.eval()
    tot_nll = torch.zeros((), device=device, dtype=torch.float64)
    tot_tok = torch.zeros((), device=device, dtype=torch.float64)
    try:
        for bi, (b, buf) in enumerate(eval_batches):
            sh = BatchShape(b, config)
            dev_buf = buf.to(device, non_blocking=(device.type == "cuda"))
            v = sh.views(dev_buf)
            tokens, formula, ev = _split_views(v, config)
            if config.fp_cond:
                if real_fp_batches is not None:
                    ev.pop("fp_bits", None)
                    rfp_p, rfp_v = real_fp_batches[bi]
                    ev["fp_probs"] = rfp_p.to(device, non_blocking=(device.type == "cuda"))
                    ev["fp_valid"] = rfp_v.to(device, non_blocking=(device.type == "cuda"))
                    _apply_db_seed_fp_evidence(ev)
                else:
                    gen = torch.Generator(device=device).manual_seed(int(fp_seed) + bi) if use_fp else None
                    _attach_fp_evidence(
                        ev,
                        config,
                        use_fp=use_fp,
                        fp_drop_p=0.0,
                        alone_fp_drop_p=0.0,
                        fp_noise_mode=fp_noise_mode,
                        formula=formula,
                        generator=gen,
                    )
            else:
                ev.pop("c_fp256", None)
                ev.pop("alone_c_fp256", None)
            with cuda_autocast(device, dtype):
                if forward_fn is not None:
                    _, sums = forward_fn(tokens, formula, ev)
                else:
                    _, sums = _batch_nll(model, tokens, formula, ev, config.pad)
            tot_nll.add_(sums[:, 0].sum(dtype=torch.float64))
            tot_tok.add_(sums[:, 1].sum(dtype=torch.float64))
    finally:
        if was_training:
            model.train()
    return float((tot_nll / tot_tok.clamp(min=1.0)).item())


def _is_rocm() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _expected_muon_second_shape(n: int, shape: torch.Size, blocks: int) -> tuple[int, ...]:
    rows, cols = shape[0] // blocks, shape[1]
    return (n, shape[0], 1) if rows >= cols else (n, blocks, 1, cols)


def _restore_opt_lrs(opt: torch.optim.Optimizer, base_lrs: list[float], device: torch.device) -> None:
    for gi, g in enumerate(opt.param_groups):
        base_lr = float(g.get("base_lr", base_lrs[gi]))
        g["base_lr"] = base_lr
        if isinstance(g["lr"], torch.Tensor):
            g["lr"] = g["lr"].to(device)
        else:
            g["lr"] = torch.tensor(float(g["lr"]), device=device)


def _load_optimizer_states(
    opts: list[torch.optim.Optimizer],
    saved_opts: list[dict],
    device: torch.device,
) -> bool:
    if len(opts) != len(saved_opts):
        return False
    all_loaded = True
    for opt, st in zip(opts, saved_opts, strict=True):
        orig_base_lrs = [float(g.get("base_lr", float(g["lr"]))) for g in opt.param_groups]
        saved_groups = st.get("param_groups") if isinstance(st, dict) else None
        if (
            not isinstance(saved_groups, list)
            or len(saved_groups) != len(opt.param_groups)
            or any(
                len(sg.get("params", ())) != len(lg["params"])
                for sg, lg in zip(saved_groups, opt.param_groups, strict=True)
            )
        ):
            opt.state.clear()
            for gi, g in enumerate(opt.param_groups):
                g["base_lr"] = orig_base_lrs[gi]
                g["lr"] = torch.tensor(orig_base_lrs[gi], device=device)
            all_loaded = False
            continue
        try:
            opt.load_state_dict(st)
            if isinstance(opt, Muon) and opt._standing:
                for group, standing in zip(opt.param_groups, opt._standing, strict=True):
                    for shape, (ps, weights, _) in standing.items():
                        s = opt.state.get(ps[0])
                        if not s:
                            continue
                        buf = s.get("momentum_buffer")
                        if buf is None or tuple(buf.shape) != tuple(weights.shape):
                            raise ValueError("muon momentum_buffer shape mismatch")
                        if group.get("normuon") and "second" in s:
                            exp_sec = _expected_muon_second_shape(len(ps), shape, int(group["blocks"]))
                            if tuple(s["second"].shape) != exp_sec:
                                raise ValueError("muon second shape mismatch")
            for s in opt.state.values():
                for k, v in list(s.items()):
                    if isinstance(v, torch.Tensor) and v.device != device:
                        s[k] = v.to(device)
            _restore_opt_lrs(opt, orig_base_lrs, device)
        except (ValueError, RuntimeError, KeyError):
            opt.state.clear()
            for gi, g in enumerate(opt.param_groups):
                g["base_lr"] = orig_base_lrs[gi]
                g["lr"] = torch.tensor(orig_base_lrs[gi], device=device)
            all_loaded = False
    return all_loaded


class _StackedGraphedUpdate:
    def __init__(
        self,
        params: list[torch.nn.Parameter],
        opts: list[torch.optim.Optimizer],
        ema: EMA,
        grad_clip: float,
        *,
        enabled: bool = True,
    ):
        self.params = params
        self.opts = opts
        self.ema = ema
        self.grad_clip = float(grad_clip)
        self.enabled = bool(enabled and params and params[0].is_cuda and not _is_rocm())
        stacked_ids: set[int] = set()
        for opt in opts:
            for standing in getattr(opt, "_standing", ()):
                for ps, _, _ in standing.values():
                    stacked_ids.update(id(p) for p in ps)
        self._stacked_idx: frozenset[int] = frozenset(i for i, p in enumerate(params) if id(p) in stacked_ids)
        self._pattern: tuple[int, ...] | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._dyn_idx: tuple[int, ...] = ()
        self._dyn_grads: list[torch.Tensor] = []
        self._warmup_stream: torch.cuda.Stream | None = None

    def _body(self) -> None:
        if self.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip)
        for opt in self.opts:
            opt.step()
        self.ema.update()

    def _zero_grads(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def __call__(self, scale: float) -> None:
        set_lr_scale(self.opts, scale)
        if self.enabled:
            active = tuple(i for i, p in enumerate(self.params) if p.grad is not None)
            if active and active == self._pattern:
                self._replay(active)
            elif active and self._pattern is None:
                self._warmup_stream = torch.cuda.Stream(device=self.params[0].device)
                eager(self._body, self._warmup_stream)
                self._pattern = active
            else:
                self._body()
        else:
            self._body()
        self._zero_grads()

    def _replay(self, active: tuple[int, ...]) -> None:
        dyn_idx = tuple(i for i in active if i not in self._stacked_idx)
        dyn_grads = [self.params[i].grad for i in dyn_idx]
        if self._graph is None:
            self._dyn_idx = dyn_idx
            self._dyn_grads = [torch.empty_like(g) for g in dyn_grads]
            if self._dyn_grads:
                torch._foreach_copy_(self._dyn_grads, dyn_grads)
                for i, grad in zip(dyn_idx, self._dyn_grads, strict=True):
                    self.params[i].grad = grad
            try:
                self._graph = capture(self._body)
                self._warmup_stream = None
            except RuntimeError:
                for i, grad in zip(dyn_idx, dyn_grads, strict=True):
                    self.params[i].grad = grad
                self._dyn_idx = ()
                self._dyn_grads = []
                self._graph = None
                self._warmup_stream = None
                self.enabled = False
                self._body()
                return
        elif self._dyn_grads:
            torch._foreach_copy_(self._dyn_grads, dyn_grads)
        self._graph.replay()


def _collate_single(items):
    return items[0]


def train_writer(
    out_dir: Path,
    config: WriterConfig | None = None,
    recipe: TrainRecipe | None = None,
    *,
    device: torch.device | str | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = recipe or TrainRecipe()
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda":
        use_expandable_segments()
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(recipe.seed)

    vocab = Vocab.default()
    max_len = config.max_len if config is not None else WriterConfig().max_len
    use_fp = bool(config.fp_cond) if config is not None else False
    corpus_kwargs = {
        "held": recipe.held,
        "vocab": vocab,
        "max_len": max_len,
        "analog_idx_dir": Path(recipe.analog_idx_dir) if recipe.analog_idx_dir else None,
        "analog_nbrs_dir": Path(recipe.analog_nbrs_dir) if recipe.analog_nbrs_dir else None,
        "distill_dir": Path(recipe.distill_dir) if recipe.distill_dir else None,
        "use_synth": recipe.use_synth,
        "use_np_prior": recipe.use_np_prior,
        "use_fp": use_fp,
        "use_struct_nbrs": recipe.use_struct_nbrs,
        "struct_nbrs_device": "cpu",
        "oof_fp_path": Path(recipe.oof_fp_path) if recipe.oof_fp_path else None,
        "cache_dir": Path(recipe.cache_dir),
        "workers": max(1, recipe.workers),
    }
    corpus = CrossfitWriterCorpus(**(corpus_kwargs | {"struct_nbrs_device": str(dev)}))
    cfg = config or WriterConfig(vocab=len(vocab), pad=vocab.pad, adducts=len(corpus.adduct_vocab))
    if cfg.adducts != len(corpus.adduct_vocab):
        cfg = WriterConfig(**(asdict(cfg) | {"adducts": len(corpus.adduct_vocab)}))

    base_buckets = SYNTH_BUCKETS if (recipe.use_synth and corpus.distill is not None) else MEASURED_BUCKETS
    buckets = make_buckets(
        base_buckets,
        recipe.alone_weight,
        alone_ctx=bool(recipe.use_struct_nbrs),
        use_oof_fp=bool(corpus.fit_oof_fp is not None and cfg.fp_cond),
    )
    shapes = [BatchShape(b, cfg) for b in buckets]

    eval_seed = recipe.seed + 99991
    eval_batches_blind = build_eval_batches(
        corpus,
        cfg,
        max_queries=recipe.eval_queries,
        batch_size=32,
        seed=eval_seed,
        with_analog=False,
    )
    eval_batches_ctx = (
        build_eval_batches(
            corpus,
            cfg,
            max_queries=recipe.eval_queries,
            batch_size=32,
            seed=eval_seed,
            with_analog=True,
        )
        if (cfg.context > 0 and corpus.analog is not None)
        else []
    )
    eval_batches_db = (
        build_eval_batches(
            corpus,
            cfg,
            max_queries=recipe.eval_queries,
            batch_size=32,
            seed=eval_seed,
            with_struct_nbrs=True,
        )
        if (recipe.use_struct_nbrs and cfg.context > 0 and corpus.struct_nbrs is not None)
        else []
    )
    real_fp_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if cfg.fp_cond and (recipe.val_real_fp_npz or recipe.val_bag_ckpt):
        eval_pick = _eval_pick_indices(len(corpus.held_mols), recipe.eval_queries, eval_seed)
        if recipe.val_real_fp_npz:
            real_fp_batches = load_val_real_fp_npz(
                recipe.val_real_fp_npz,
                corpus,
                eval_pick,
                fp_bits=cfg.fp_bits,
                batch_size=32,
            )
        elif recipe.val_bag_ckpt:
            real_fp_batches = precompute_val_real_fp_batches(
                corpus,
                recipe.val_bag_ckpt,
                eval_pick,
                dev,
                fp_bits=cfg.fp_bits,
                batch_size=32,
            )
    if recipe.workers > 0:
        corpus.release_cache()
        corpus_for_ds = None
        del corpus
        corpus_ref = None
    else:
        corpus_for_ds = corpus
        corpus_ref = corpus

    model = AnalogWriter(cfg, vocab).to(dev)
    step = 0
    best_eval = math.inf
    no_improve_evals = 0
    last_ckpt = out_dir / "last.pt"
    saved: dict | None = None
    if last_ckpt.is_file():
        saved = torch.load(last_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
    elif recipe.init_ckpt:
        init_info = load_init_checkpoint(model, recipe.init_ckpt, dev, vocab=vocab)
        print(json.dumps(init_info), flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    hidden = model.hidden_matrices()
    opts = make_optimizers(model, hidden, recipe, stacked=True)
    ema_decay = 1.0 - 1.0 / max(1, recipe.ema_steps)
    ema = EMA(params, ema_decay, fused=(dev.type == "cuda"))

    if saved is not None:
        if "ema" in saved:
            ema_st = saved["ema"]
            if "avg" in ema_st:
                ema_st = dict(ema_st, avg=[t.to(dev) for t in ema_st["avg"]])
            if isinstance(ema_st.get("n"), torch.Tensor):
                ema_st["n"] = ema_st["n"].to(dev)
            ema.load_state_dict(ema_st)
        if "opts" in saved and not _load_optimizer_states(opts, saved["opts"], dev):
            print(json.dumps({"resume_opts_reset": True}), flush=True)
        step = int(saved.get("step", 0))
        best_eval = float(saved.get("best_eval", math.inf))
        del saved

    dtype = amp_dtype(dev) if dev.type == "cuda" else None
    use_scaler = dev.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    updater = _StackedGraphedUpdate(
        params,
        opts,
        ema,
        recipe.grad_clip,
        enabled=(recipe.compile_model and dev.type == "cuda" and not use_scaler and not _is_rocm()),
    )

    def _forward_loss(tok: torch.Tensor, fm: torch.Tensor, ev: dict[str, torch.Tensor]):
        return _batch_nll(model, tok, fm, ev, cfg.pad)

    def _eval_forward_loss(tok: torch.Tensor, fm: torch.Tensor, ev: dict[str, torch.Tensor]):
        return _batch_nll(model, tok, fm, ev, cfg.pad)

    eval_shapes = {b for b, _ in (*eval_batches_blind, *eval_batches_ctx, *eval_batches_db)}
    fp_sampler: Callable[[torch.Tensor, torch.Tensor | None, int], tuple[torch.Tensor, torch.Tensor]] | None = None
    if recipe.compile_model and dev.type == "cuda":
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit,
            len(buckets) + len(eval_shapes) + 12,
        )
        forward_loss = compiled(
            _forward_loss,
            variants=len(buckets) + 2,
            fullgraph=False,
            dynamic=False,
        )
        eval_forward_loss = compiled(
            _eval_forward_loss,
            variants=max(6, 2 * len(eval_shapes) + 2),
            fullgraph=False,
            dynamic=False,
        )
        if cfg.fp_cond and recipe.fp_noise_mode == "correlated":
            fp_c = _fp_const(dev)
            fp_bw = _byte_weights(dev, cfg.fp_bits // 8)
            fp_drop_p = float(recipe.fp_drop_p)
            alone_fp_drop_p = float(recipe.alone_fp_drop_p)

            def _correlated_fp_train(fp_bits_u8: torch.Tensor, fm: torch.Tensor | None, q_n: int):
                return _sample_correlated_fp_impl(
                    fp_bits_u8,
                    fp_c,
                    fp_bw,
                    formula=fm,
                    ctx_fp_bits_u8=None,
                    queries=q_n,
                    fp_drop_p=fp_drop_p,
                    alone_fp_drop_p=alone_fp_drop_p,
                    generator=None,
                )

            fp_sampler = compiled(
                _correlated_fp_train,
                variants=len(buckets) + 2,
                fullgraph=False,
                dynamic=False,
            )
    else:
        forward_loss = _forward_loss
        eval_forward_loss = _eval_forward_loss

    ds = WriterBatchDataset(
        corpus_for_ds,
        cfg,
        corpus_kwargs=corpus_kwargs if recipe.workers > 0 else None,
        buckets=buckets,
        seed=recipe.seed + step,
        aug_rate=recipe.aug_rate,
        ce_drop_p=recipe.ce_drop_p,
        ctx_drop_p=recipe.ctx_drop_p,
        random_smiles_p=recipe.random_smiles_p,
        hard_analog_curriculum=recipe.hard_analog_curriculum,
        use_struct_nbrs=recipe.use_struct_nbrs,
        alone_ctx_p=recipe.alone_ctx_p,
    )
    loader = DataLoader(
        ds,
        batch_size=1,
        num_workers=recipe.workers,
        collate_fn=_collate_single,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(recipe.workers > 0),
        prefetch_factor=2 if recipe.workers > 0 else None,
        multiprocessing_context="forkserver" if recipe.workers > 0 else None,
    )

    schema_tag = WRITER_DATA_SCHEMA_V2 if cfg.fp_cond else WRITER_DATA_SCHEMA

    def _weights_state() -> dict:
        with ema.applied():
            ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {
            "schema": schema_tag,
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "ema_model": ema_state,
            "config": asdict(cfg),
            "recipe": asdict(recipe),
            "vocab": vocab.tokens,
            "held": recipe.held,
            "step": step,
            "best_eval": best_eval,
        }

    def _state() -> dict:
        return _weights_state() | {
            "ema": ema.state_dict(),
            "opts": [o.state_dict() for o in opts],
        }

    ckpt = Checkpointer(last_ckpt, _state, minutes=recipe.ckpt_minutes)
    t_start = time.monotonic()
    t_log = t_start
    logged_step = step
    run_nll = torch.zeros((), device=dev, dtype=torch.float32)
    run_tok = torch.zeros((), device=dev, dtype=torch.float32)
    waited = Waited(loader)
    model.train()
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    last_eval_blind = math.inf
    last_eval_fp = math.inf
    last_eval_ctx = math.inf
    last_eval_real_fp = math.inf
    last_eval_ctx_real_fp = math.inf
    last_eval_db_real_fp = math.inf

    try:
        with freeze_gc():
            for b_id, cpu_buf in waited:
                if step >= recipe.steps:
                    break
                if recipe.minutes > 0.0 and (time.monotonic() - t_start) >= recipe.minutes * 60.0:
                    break
                dev_buf = cpu_buf.to(dev, non_blocking=(dev.type == "cuda"))
                v = shapes[b_id].views(dev_buf)
                tokens, formula, ev = _split_views(v, cfg)
                if cfg.fp_cond:
                    _attach_fp_evidence(
                        ev,
                        cfg,
                        use_fp=True,
                        fp_drop_p=recipe.fp_drop_p,
                        alone_fp_drop_p=recipe.alone_fp_drop_p,
                        fp_noise_mode=recipe.fp_noise_mode,
                        formula=formula,
                        correlated_fn=fp_sampler,
                    )

                scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr

                with cuda_autocast(dev, dtype):
                    loss, sums = forward_loss(tokens, formula, ev)

                if use_scaler:
                    set_lr_scale(opts, scale)
                    scaler.scale(loss).backward()
                    if recipe.grad_clip > 0.0:
                        for opt in opts:
                            scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(params, recipe.grad_clip)
                    for opt in opts:
                        scaler.step(opt)
                    scaler.update()
                    ema.update()
                    for opt in opts:
                        opt.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    updater(scale)

                step += 1
                with torch.no_grad():
                    run_nll.add_(sums[:, 0].sum())
                    run_tok.add_(sums[:, 1].sum())

                if step % recipe.log_every == 0 or step == recipe.steps:
                    now = time.monotonic()
                    dt = max(now - t_log, 1e-6)
                    rate = (step - logged_step) / dt
                    wait_share = waited.take() / dt
                    nll_val = float((run_nll / run_tok.clamp(min=1.0)).item())
                    run_nll.zero_()
                    run_tok.zero_()
                    rec = {
                        "step": step,
                        "train_nll": round(nll_val, 5),
                        "lr_scale": round(scale, 5),
                        "steps_per_s": round(rate, 3),
                        "wait_share": round(wait_share, 3),
                    }
                    print(json.dumps(rec), flush=True)
                    t_log = now
                    logged_step = step

                if step % recipe.eval_every == 0 or step == recipe.steps:
                    fp_eval_seed = recipe.seed + 77773
                    with ema.applied():
                        val_blind = evaluate_nll(
                            model,
                            eval_batches_blind,
                            cfg,
                            dev,
                            dtype,
                            use_fp=False,
                            forward_fn=eval_forward_loss,
                        )
                        val_fp = (
                            evaluate_nll(
                                model,
                                eval_batches_blind,
                                cfg,
                                dev,
                                dtype,
                                use_fp=True,
                                fp_seed=fp_eval_seed,
                                fp_noise_mode=recipe.fp_noise_mode,
                                forward_fn=eval_forward_loss,
                            )
                            if cfg.fp_cond
                            else float("nan")
                        )
                        val_ctx = (
                            evaluate_nll(
                                model,
                                eval_batches_ctx,
                                cfg,
                                dev,
                                dtype,
                                use_fp=bool(cfg.fp_cond),
                                fp_seed=fp_eval_seed,
                                fp_noise_mode=recipe.fp_noise_mode,
                                forward_fn=eval_forward_loss,
                            )
                            if eval_batches_ctx
                            else float("nan")
                        )
                        val_real_fp = (
                            evaluate_nll(
                                model,
                                eval_batches_blind,
                                cfg,
                                dev,
                                dtype,
                                use_fp=True,
                                real_fp_batches=real_fp_batches,
                                forward_fn=eval_forward_loss,
                            )
                            if real_fp_batches is not None
                            else float("nan")
                        )
                        val_ctx_real_fp = (
                            evaluate_nll(
                                model,
                                eval_batches_ctx,
                                cfg,
                                dev,
                                dtype,
                                use_fp=True,
                                real_fp_batches=real_fp_batches,
                                forward_fn=eval_forward_loss,
                            )
                            if (real_fp_batches is not None and eval_batches_ctx)
                            else float("nan")
                        )
                        val_db_real_fp = (
                            evaluate_nll(
                                model,
                                eval_batches_db,
                                cfg,
                                dev,
                                dtype,
                                use_fp=bool(cfg.fp_cond),
                                fp_seed=fp_eval_seed,
                                fp_noise_mode=recipe.fp_noise_mode,
                                real_fp_batches=real_fp_batches,
                                forward_fn=eval_forward_loss,
                            )
                            if eval_batches_db
                            else float("nan")
                        )
                    last_eval_blind = val_blind
                    last_eval_fp = val_fp
                    last_eval_ctx = val_ctx
                    last_eval_real_fp = val_real_fp
                    last_eval_ctx_real_fp = val_ctx_real_fp
                    last_eval_db_real_fp = val_db_real_fp
                    if real_fp_batches is not None and math.isfinite(val_real_fp):
                        if math.isfinite(val_db_real_fp) and math.isfinite(val_ctx_real_fp) and math.isfinite(val_blind):
                            sel_val = (
                                0.30 * val_real_fp
                                + 0.30 * val_ctx_real_fp
                                + 0.25 * val_db_real_fp
                                + 0.15 * val_blind
                            )
                        elif math.isfinite(val_ctx_real_fp) and math.isfinite(val_blind):
                            sel_val = 0.4 * val_real_fp + 0.4 * val_ctx_real_fp + 0.2 * val_blind
                        elif math.isfinite(val_ctx_real_fp):
                            sel_val = 0.5 * val_real_fp + 0.5 * val_ctx_real_fp
                        elif math.isfinite(val_blind):
                            sel_val = 0.5 * val_real_fp + 0.5 * val_blind
                        else:
                            sel_val = val_real_fp
                    else:
                        sel_val = (
                            val_ctx
                            if math.isfinite(val_ctx)
                            else (val_fp if math.isfinite(val_fp) else val_blind)
                        )
                    if math.isfinite(sel_val) and sel_val < best_eval:
                        best_eval = sel_val
                        no_improve_evals = 0
                        save_atomic(_weights_state(), out_dir / "best.pt")
                    elif math.isfinite(sel_val):
                        no_improve_evals += 1
                    eval_rec: dict[str, object] = {
                        "step": step,
                        "val_nll_blind": round(val_blind, 5) if math.isfinite(val_blind) else None,
                        "val_nll_ctx": round(val_ctx, 5) if math.isfinite(val_ctx) else None,
                        "best_val_nll": round(best_eval, 5) if math.isfinite(best_eval) else None,
                    }
                    if cfg.fp_cond:
                        eval_rec["val_nll_fp"] = round(val_fp, 5) if math.isfinite(val_fp) else None
                    if real_fp_batches is not None:
                        eval_rec["val_nll_real_fp"] = round(val_real_fp, 5) if math.isfinite(val_real_fp) else None
                        eval_rec["val_nll_ctx_real_fp"] = (
                            round(val_ctx_real_fp, 5) if math.isfinite(val_ctx_real_fp) else None
                        )
                    if eval_batches_db:
                        eval_rec["val_nll_db_real_fp"] = (
                            round(val_db_real_fp, 5) if math.isfinite(val_db_real_fp) else None
                        )
                    print(json.dumps(eval_rec), flush=True)
                    if recipe.early_stop_patience > 0 and no_improve_evals >= recipe.early_stop_patience:
                        break
                    if step < recipe.steps:
                        ckpt.maybe_save()
                else:
                    ckpt.maybe_save()
                if step >= recipe.steps:
                    break
    finally:
        ckpt.maybe_save(force=True)
        ckpt.close()
        if corpus_ref is not None:
            corpus_ref.release_cache()

    if step >= recipe.steps:
        save_atomic(_weights_state(), out_dir / "final.pt")

    summary = {
        "schema": schema_tag,
        "step": step,
        "target_steps": recipe.steps,
        "held": list(recipe.held),
        "val_nll_blind": last_eval_blind,
        "val_nll_fp": last_eval_fp,
        "val_nll_ctx": last_eval_ctx,
        "val_nll_real_fp": last_eval_real_fp,
        "val_nll_ctx_real_fp": last_eval_ctx_real_fp,
        "val_nll_db_real_fp": last_eval_db_real_fp,
        "best_val_nll": best_eval,
        "params": sum(p.numel() for p in model.parameters()),
        "wall_s": round(time.monotonic() - t_start, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if dev.type == "cuda" else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
