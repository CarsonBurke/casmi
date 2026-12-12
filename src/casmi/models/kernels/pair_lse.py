"""Forward-only FiLM/pair MLP and row log-sum-exp for sorted read pairs.

No pair-sized activation reaches global memory. Fixed pair tiles gather projected
fragments, run both matrix products and reduce contiguous formula rows. Only the
first/last row of each tile survives into a much smaller reduction level. Repeating
that reduction balances even an all-padding batch without floating-point atomics.

The CUDA path takes power-of-two widths >= 16 (the model's d_pair) and fp32 parameters, with bf16 hidden
linear boundaries under CUDA autocast. CPU dispatch runs the original torch
sequence, including its native autocast behavior. Call under no_grad/inference_mode:
this operator deliberately has no backward. Pointwise FMA contraction matches
the compiled torch read: disabling it can cross bf16 rounding boundaries before
the hidden linear, amplified by LayerNorm and the trained output head.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from casmi.forward.likelihood import scatter_lse
from casmi.forward.model import LOGIT_CAP


@triton.jit
def _segadd(ka, va, kb, vb):
    return kb, tl.where(ka == kb, va + vb, vb)


@triton.jit
def _store_segments(keys, values, OUT, NEXT_KEYS, NEXT_VALUES, N: tl.constexpr,
                    R: tl.constexpr, ITEMS: tl.constexpr, BI: tl.constexpr,
                    B: tl.constexpr, FINAL: tl.constexpr):
    """Emit complete segments and two boundary records, in sorted order.

    Equal first/last keys use one nonzero record and a zero second record. Every
    row is written exactly once, at the level where its full segment fits a tile.
    Keys R are the masked tail and never write OUT.
    """
    block = tl.program_id(0)
    lane, col = tl.arange(0, B), tl.arange(0, BI)
    _, sums = tl.associative_scan((tl.broadcast_to(keys[:, None], (B, BI)), values), 0, _segadd)
    nextkey = tl.gather(keys, tl.minimum(lane + 1, B - 1), 0)
    last = (lane == B - 1) | (keys != nextkey)
    if FINAL:
        tl.store(OUT + keys[:, None].to(tl.int64) * ITEMS + col[None, :], tl.log(sums),
                 last[:, None] & (keys[:, None] < R) & (col[None, :] < ITEMS))
    else:
        firstkey = tl.min(keys, 0)
        lastkey = tl.max(tl.where(keys < R, keys, -1), 0)
        interior = (keys != firstkey) & (keys != lastkey) & (keys < R)
        tl.store(OUT + keys[:, None].to(tl.int64) * ITEMS + col[None, :], tl.log(sums),
                 (last & interior)[:, None] & (col[None, :] < ITEMS))
        side = tl.where(keys == firstkey, 0, 1)
        boundary = last & (keys < R) & ~interior
        tl.store(NEXT_VALUES + (block * 2 + side[:, None]).to(tl.int64) * ITEMS + col[None, :], sums,
                 boundary[:, None] & (col[None, :] < ITEMS))
        # If the tile has only one row, side 1 still needs an initialized value.
        if firstkey == lastkey:
            tl.store(NEXT_VALUES + (block * 2 + 1) * ITEMS + col, 0.0, col < ITEMS)
        tl.store(NEXT_KEYS + block * 2, firstkey)
        tl.store(NEXT_KEYS + block * 2 + 1, tl.where(lastkey >= 0, lastkey, R))


@triton.jit
def _prepare(G, W, BIAS, SCALE, CAST_W, CAST_B,
             S: tl.constexpr, D: tl.constexpr, GS: tl.constexpr, BF16: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gamma = tl.load(G + (i // D) * GS + i % D, i < S * D, 0)
    tl.store(SCALE + i, 1.0 + libdevice.tanh(gamma), i < S * D)
    if BF16:
        w = tl.load(W + i, i < D * D, 0)
        b = tl.load(BIAS + i, i < D, 0)
        tl.store(CAST_W + i, w, i < D * D)
        tl.store(CAST_B + i, b, i < D)


@triton.jit
def _pair_head(P, G, BET, W, BIAS, NW, NB, OW, OB, PF, PR, RS,
               OUT, NK, NV, MAXIMUM,
               NP: tl.constexpr, R: tl.constexpr, ITEMS: tl.constexpr, BI: tl.constexpr,
               D: tl.constexpr, KS: tl.constexpr, GS: tl.constexpr, BS: tl.constexpr,
               EPS: tl.constexpr, CAP: tl.constexpr, BF16: tl.constexpr,
               BLOCK: tl.constexpr, FINAL: tl.constexpr):
    block = tl.program_id(0)
    lane, d = tl.arange(0, BLOCK), tl.arange(0, D)
    pair = block * BLOCK + lane
    valid = pair < NP
    row = tl.load(PR + pair, valid, R).to(tl.int32)
    frag = tl.load(PF + pair, valid, 0).to(tl.int64)
    spec = tl.load(RS + row, valid, 0).to(tl.int64)
    k = tl.arange(0, KS)
    y = tl.full((BLOCK, D), 0.0, tl.float32)
    # Keep only one KS-wide (32, or D if smaller) operand slice live. A full 128x128 fp32
    # weight tile plus TF32x3 decompositions spills heavily on sm_120.
    for step in range(D // KS):
        kk = step * KS + k
        x = tl.load(P + frag[:, None] * D + kk[None, :], valid[:, None], 0).to(tl.float32)
        scale = tl.load(G + spec[:, None] * GS + kk[None, :], valid[:, None], 0)
        beta = tl.load(BET + spec[:, None] * BS + kk[None, :], valid[:, None], 0)
        x = x * scale + beta
        x = (0.5 * x) * (1.0 + libdevice.erf(x * 0.7071067811865476))
        w = tl.load(W + kk[:, None] + d[None, :] * D)
        if BF16:
            y = tl.dot(x.to(tl.bfloat16), w.to(tl.bfloat16), y)
        else:
            y = tl.dot(x, w, y, input_precision="tf32x3")
    bias = tl.load(BIAS + d)
    if BF16:
        y = (y + bias.to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    else:
        y = y + bias[None, :]
    mean = tl.sum(y, 1) / D
    centered = y - mean[:, None]
    var = tl.sum(centered * centered, 1) / D
    nw, nb = tl.load(NW + d), tl.load(NB + d)
    y = (centered * tl.rsqrt(var[:, None] + EPS)) * nw[None, :] + nb[None, :]
    y = (0.5 * y) * (1.0 + libdevice.erf(y * 0.7071067811865476))
    col = tl.arange(0, BI)
    raw = tl.full((BLOCK, BI), 0.0, tl.float32)
    for step in tl.static_range(D // KS):
        kk = step * KS + k
        part = tl.gather(y, tl.broadcast_to(kk[None, :], (BLOCK, KS)), 1)
        ow = tl.load(OW + kk[:, None] + col[None, :] * D, col[None, :] < ITEMS, 0)
        raw = tl.dot(part, ow, raw, input_precision="tf32x3")
    ob = tl.load(OB + col, col < ITEMS, 0)
    raw = raw + ob[None, :]
    maximum = tl.max(tl.max(tl.where(valid[:, None] & (col[None, :] < ITEMS), tl.abs(raw), 0), 0), 0)
    tl.store(MAXIMUM + block, maximum)
    capped = CAP * libdevice.tanh(raw / CAP)
    values = tl.where(valid[:, None] & (col[None, :] < ITEMS), tl.exp(capped), 0.0)
    _store_segments(row, values, OUT, NK, NV, NP, R, ITEMS, BI, BLOCK, FINAL)


@triton.jit
def _finish(KEYS, VALUES, OUT, NEXT_KEYS, NEXT_VALUES,
            N: tl.constexpr, R: tl.constexpr, ITEMS: tl.constexpr,
            BI: tl.constexpr, BLOCK: tl.constexpr, FINAL: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BI)
    keys = tl.load(KEYS + ix, ix < N, R)
    val = tl.load(VALUES + ix[:, None] * ITEMS + col[None, :],
                  (ix[:, None] < N) & (col[None, :] < ITEMS), 0)
    _store_segments(keys, val, OUT, NEXT_KEYS, NEXT_VALUES, N, R, ITEMS, BI, BLOCK, FINAL)


def pair_lse_reference(projected: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                       weight: torch.Tensor, bias: torch.Tensor, norm_weight: torch.Tensor,
                       norm_bias: torch.Tensor, out_weight: torch.Tensor, out_bias: torch.Tensor,
                       pair_frag: torch.Tensor, pair_row: torch.Tensor, row_spec: torch.Tensor,
                       eps: float = 1e-5, cap: float = LOGIT_CAP) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact torch sequence replaced by pair_lse; also return detached raw absmax.

    This remains differentiable as an accuracy oracle. Only the public fused
    operator rejects grad-enabled calls. Empty pair sets have raw absmax zero.
    """
    spec = row_spec[pair_row]
    h = projected[pair_frag] * (1 + torch.tanh(gamma[spec])) + beta[spec]
    h = F.gelu(h)
    h = F.linear(h, weight, bias)
    h = F.layer_norm(h, (weight.shape[0],), norm_weight, norm_bias, eps)
    h = F.gelu(h)
    with torch.autocast(projected.device.type, enabled=False):
        raw = F.linear(h.float(), out_weight, out_bias)
        logits = cap * torch.tanh(raw / cap)
    maximum = raw.detach().abs().amax() if raw.numel() else raw.new_zeros(())
    return scatter_lse(logits, pair_row, row_spec.numel()), maximum


@triton_op("casmi::pair_lse", mutates_args={})
def _pair_lse(projected: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
              weight: torch.Tensor, bias: torch.Tensor, norm_weight: torch.Tensor,
              norm_bias: torch.Tensor, out_weight: torch.Tensor, out_bias: torch.Tensor,
              pair_frag: torch.Tensor, pair_row: torch.Tensor, row_spec: torch.Tensor,
              eps: float, cap: float, bf16: bool) -> tuple[torch.Tensor, torch.Tensor]:
    pairs, rows, items = pair_row.numel(), row_spec.numel(), out_bias.numel()
    out = torch.full((rows, items), -torch.inf, device=projected.device, dtype=torch.float32)
    if not pairs:
        return out, torch.zeros((), device=projected.device, dtype=torch.float32)
    scale = torch.empty(gamma.shape, device=projected.device, dtype=torch.float32)
    cast_weight = torch.empty_like(weight, dtype=torch.bfloat16) if bf16 else weight
    cast_bias = torch.empty_like(bias, dtype=torch.bfloat16) if bf16 else bias
    width = projected.shape[1]
    wrap_triton(_prepare)[(triton.cdiv(max(gamma.numel(), width * width if bf16 else 0), 256),)](
        gamma, weight, bias, scale, cast_weight, cast_bias,
        gamma.shape[0], width, gamma.stride(0), bf16, 256, num_warps=4)
    block = 32
    blocks = triton.cdiv(pairs, block)
    keys = torch.empty((blocks * 2,), device=projected.device, dtype=torch.int32)
    values = torch.empty((blocks * 2, items), device=projected.device, dtype=torch.float32)
    maxima = torch.empty((blocks,), device=projected.device, dtype=torch.float32)
    bi = max(16, triton.next_power_of_2(items))
    wrap_triton(_pair_head)[(blocks,)](
        projected, scale, beta, cast_weight, cast_bias, norm_weight, norm_bias, out_weight, out_bias,
        pair_frag, pair_row, row_spec, out, keys, values, maxima,
        pairs, rows, items, bi, width, min(32, width), scale.stride(0), beta.stride(0), eps, cap, bf16,
        block, blocks == 1, num_warps=4, num_stages=1, enable_fp_fusion=True)
    n = blocks * 2
    while blocks > 1:
        blocks = triton.cdiv(n, 128)
        next_keys = torch.empty((blocks * 2,), device=projected.device, dtype=torch.int32)
        next_values = torch.empty((blocks * 2, items), device=projected.device, dtype=torch.float32)
        wrap_triton(_finish)[(blocks,)](
            keys, values, out, next_keys, next_values, n, rows, items, bi, 128, blocks == 1,
            num_warps=4, enable_fp_fusion=True)
        keys, values, n = next_keys, next_values, blocks * 2
    return out, maxima.amax()


@_pair_lse.register_kernel("cpu")
def _cpu(projected: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
         weight: torch.Tensor, bias: torch.Tensor, norm_weight: torch.Tensor,
         norm_bias: torch.Tensor, out_weight: torch.Tensor, out_bias: torch.Tensor,
         pair_frag: torch.Tensor, pair_row: torch.Tensor, row_spec: torch.Tensor,
         eps: float, cap: float, bf16: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return pair_lse_reference(projected, gamma, beta, weight, bias, norm_weight, norm_bias,
                              out_weight, out_bias, pair_frag, pair_row, row_spec, eps, cap)


def pair_lse(projected: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
             weight: torch.Tensor, bias: torch.Tensor, norm_weight: torch.Tensor,
             norm_bias: torch.Tensor, out_weight: torch.Tensor, out_bias: torch.Tensor,
             pair_frag: torch.Tensor, pair_row: torch.Tensor, row_spec: torch.Tensor,
             eps: float = 1e-5, cap: float = LOGIT_CAP) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (row_logits [R, ITEMS] fp32, detached scalar raw-logit absmax).

    pair_row must be nondecreasing and in [0,R); empty rows give -inf. All pairs,
    including padding at row R-1, count. Valid pair_frag and row_spec indexes are
    required. The checks below inspect metadata only, so capture never host-syncs.
    CUDA supports fp32 and CUDA bf16 autocast; its parameters/FiLM stay fp32.
    Gamma/beta may be chunks of a wider conditioning tensor (strided dim 0).
    CPU uses the exact original torch sequence and supports arbitrary widths.
    """
    floats = (projected, gamma, beta, weight, bias, norm_weight, norm_bias, out_weight, out_bias)
    indexes = (pair_frag, pair_row, row_spec)
    if torch.is_grad_enabled() and any(t.requires_grad for t in floats):
        raise RuntimeError("pair_lse is forward-only; use no_grad/inference_mode or the autograd torch path")
    if any(t.device != projected.device for t in (*floats, *indexes)):
        raise ValueError("pair_lse inputs must share one device")
    if any(t.ndim != 1 or t.dtype not in (torch.int32, torch.int64) or not t.is_contiguous() for t in indexes):
        raise ValueError("pair_lse indexes must be contiguous int32/int64 vectors")
    if pair_frag.shape != pair_row.shape or not math.isfinite(eps) or eps <= 0 or cap != LOGIT_CAP:
        raise ValueError("pair_lse requires equally shaped pairs, eps > 0 and the model LOGIT_CAP")
    if projected.device.type == "cuda":
        # Autocast at float32 (an fp32 read's graph) casts nothing: it is the fp32 path.
        amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
        if amp not in (torch.bfloat16, torch.float32):
            raise ValueError("pair_lse supports bf16 CUDA autocast or fp32")
        bf16 = amp == torch.bfloat16
        width = projected.shape[-1]
        # Under bf16 autocast the projection is bf16, or fp32 after `fragment_context` (its residual stream is fp32);
        # the kernel widens either to fp32 for FiLM, as the reference's type promotion does.
        if (projected.ndim != 2 or width < 16 or width & (width - 1)
                or projected.dtype not in ((torch.bfloat16, torch.float32) if bf16 else (torch.float32,))):
            raise ValueError("CUDA pair_lse requires projected [F, D] (D a power of two >= 16), bf16 or fp32 under bf16 "
                             "autocast, fp32 otherwise")
        items = out_bias.numel()
        shapes = ((gamma, (gamma.shape[0], width)), (beta, gamma.shape), (weight, (width, width)),
                  (bias, (width,)), (norm_weight, (width,)), (norm_bias, (width,)),
                  (out_weight, (items, width)), (out_bias, (items,)))
        if not 1 <= items <= 64 or any(t.shape != s or t.dtype != torch.float32 for t, s in shapes):
            raise ValueError("CUDA pair_lse needs fp32 FiLM/parameters of the projection's width and 1..64 items")
        if any(not t.is_contiguous() for t in (projected, *floats[3:])) or gamma.stride(1) != 1 or beta.stride(1) != 1:
            raise ValueError("CUDA pair_lse needs contiguous projection/parameters and contiguous FiLM features")
        if row_spec.numel() >= 2**31 or projected.shape[0] == 0 or gamma.shape[0] == 0:
            raise ValueError("CUDA pair_lse requires nonempty sources and fewer than 2**31 rows")
    else:
        bf16 = False
    return _pair_lse(*floats, *indexes, eps, cap, bf16)
