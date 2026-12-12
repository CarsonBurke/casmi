"""Pool four rooted site codes into channel evidence with a shared background.

The candidate's sites are unordered. A live site has four strictly positive
indices in the query's score table. Four zeros denote an absent site. Keep
scores and reductions in FP32 through each log partition and gradient sum.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


def _check(table: Tensor, codes: Tensor) -> None:
    if table.ndim != 3 or table.shape[-1] != 16 or table.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expected BF16 or FP32 table [B,V,16]")
    if codes.ndim != 4 or codes.shape[-1] != 4 or codes.dtype != torch.int16:
        raise ValueError("expected int16 site codes [B,K,S,4]")
    if table.device != codes.device or table.shape[0] != codes.shape[0]:
        raise ValueError("expected matching batches and devices")
    if not table.is_contiguous() or not codes.is_contiguous():
        raise ValueError("both inputs must be contiguous")
    if not 1 <= table.shape[1] <= 32768 or not 1 <= codes.shape[2] <= 64:
        raise ValueError("expected at most 32768 IDs and 64 sites")


def reference(table: Tensor, codes: Tensor) -> Tensor:
    """Independent PyTorch oracle. Cast before gathering so shared gradients sum in FP32."""
    _check(table, codes)
    if (
        codes.device.type == "cpu"
        and not (((codes == 0).all(-1) | (codes > 0).all(-1)) & (codes.int() < table.size(1)).all(-1)).all()
    ):
        raise ValueError("expected zero-filled padding or four valid positive IDs")
    live = codes[..., :1] != 0
    b = torch.arange(len(table), device=table.device)
    x = 0.5 * table.float()[b[:, None, None, None], codes.long()].sum(-2)
    n = live.sum(-2).float()
    mean = x.masked_fill(~live, 0.0).sum(-2) / n.clamp_min(1)

    def evidence(scores: Tensor) -> Tensor:
        with_background = torch.nn.functional.pad(scores.masked_fill(~live, -torch.inf), (0, 0, 1, 0))
        return with_background.logsumexp(-2) - n.log1p()

    marginal = evidence(x)
    pair = evidence(x + x.roll(-1, -1))
    return torch.cat((mean, marginal, pair - marginal - marginal.roll(-1, -1)), -1)


@triton.jit
def _partition(scores, live, BACKWARD: tl.constexpr):
    # The background has logit zero and no learned embedding.
    peak = tl.maximum(0.0, tl.max(scores, 0))
    weight = tl.where(live[:, None], tl.exp(scores - peak[None, :]), 0.0)
    normalizer = tl.exp(-peak) + tl.sum(weight, 0)
    if BACKWARD:
        return weight / normalizer[None, :]
    else:
        return peak + tl.log(normalizer)


@triton.jit
def _fused(
    TABLE,
    CODES,
    OUT,
    GRAD,
    V: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # One programme owns all channels and sites of the same candidate.
    row = tl.program_id(0)
    site = tl.arange(0, BLOCK)
    channel = tl.arange(0, 16)
    right = (channel + 1) % 16
    base = CODES + (row * S + site) * 4
    i0 = tl.load(base, site < S, 0).to(tl.int32)
    i1 = tl.load(base + 1, site < S, 0).to(tl.int32)
    i2 = tl.load(base + 2, site < S, 0).to(tl.int32)
    i3 = tl.load(base + 3, site < S, 0).to(tl.int32)
    live = (i0 > 0) & (i1 > 0) & (i2 > 0) & (i3 > 0) & (i0 < V) & (i1 < V) & (i2 < V) & (i3 < V)
    count = tl.sum(live.to(tl.int32), 0).to(tl.float32)
    offset = (row // K) * V * 16 + channel
    x = tl.full((BLOCK, 16), 0.0, tl.float32)
    indices = (i0, i1, i2, i3)
    for j in tl.static_range(4):
        index = indices[j]
        ptr = TABLE + offset[None, :] + index[:, None] * 16
        x += tl.load(ptr, live[:, None], 0.0).to(tl.float32)
    x *= 0.5
    pair = x + tl.gather(x, tl.broadcast_to(right[None, :], (BLOCK, 16)), axis=1)
    one = _partition(x, live, BACKWARD)
    two = _partition(pair, live, BACKWARD)
    out = OUT + row * 48 + channel
    if BACKWARD:
        left = (channel + 15) % 16
        gp = tl.load(out + 32)
        gm = tl.load(out + 16) - gp - tl.gather(gp, left, 0)
        gpair = two * gp[None, :]
        dx = tl.load(out)[None, :] / tl.maximum(count, 1.0) + one * gm[None, :]
        dx += gpair + tl.gather(gpair, tl.broadcast_to(left[None, :], (BLOCK, 16)), axis=1)
        for j in tl.static_range(4):
            index = indices[j]
            addr = GRAD + offset[None, :] + index[:, None] * 16
            tl.atomic_add(addr, dx * 0.5, mask=live[:, None], sem="relaxed")
    else:
        # Signal malformed producers without a host sync or an invalid load.
        invalid = tl.max((~live & ((i0 | i1 | i2 | i3) != 0)).to(tl.int32), 0)
        norm = tl.log(count + 1.0)
        mean = tl.sum(x, 0) / tl.maximum(count, 1.0)
        marginal = one - norm
        joint = (two - norm) - marginal - tl.gather(marginal, right, 0)
        tl.store(out, tl.where(invalid != 0, float("nan"), mean))
        tl.store(out + 16, marginal)
        tl.store(out + 32, joint)


def _launch(table: Tensor, codes: Tensor, output: Tensor, grad: Tensor | None) -> None:
    b, k, s = codes.shape[:3]
    if b and k:
        with torch.cuda.device(table.device):
            _fused[(b * k,)](
                table,
                codes,
                output,
                grad,
                table.shape[1],
                k,
                s,
                triton.next_power_of_2(s),
                grad is not None,
                num_warps=4,
            )


class _Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table: Tensor, codes: Tensor) -> Tensor:
        result = torch.empty((*codes.shape[:2], 48), device=table.device, dtype=torch.float32)
        _launch(table, codes, result, None)
        ctx.save_for_backward(table, codes)
        return result

    @staticmethod
    def backward(ctx, upstream: Tensor):
        table, codes = ctx.saved_tensors
        grad = torch.zeros_like(table, dtype=torch.float32)
        _launch(table, codes, upstream.contiguous(), grad)
        return grad.to(table.dtype), None


def pool(table: Tensor, codes: Tensor) -> Tensor:
    """Return FP32 [B,K,48] means, marginal evidence and cyclic pair interactions."""
    if table.device.type == "cpu":
        return reference(table, codes)
    _check(table, codes)
    if not table.is_cuda:
        raise ValueError("expected CUDA tensors")
    return _Pool.apply(table, codes)
