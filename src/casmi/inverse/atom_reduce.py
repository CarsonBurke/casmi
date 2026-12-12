"""Log-mean-exp atom evidence, accumulated across scans with learned weights.

Each (owner, head, candidate) program sees a complete set of observed ions.
Within each ion, subtract the maximum over live atoms before exponentiation.
Recompute the normalizer in backward. Dot gradients are local. The only
shared gradient, acquisition influence, sums candidate partials in fixed order.
"""

import torch
import triton
import triton.language as tl


def reference(dots, valid, influence, scale=1.0):
    """FP32 oracle. Empty candidates have identically zero evidence."""
    b, _, _, k, n = dots.shape
    mask = valid.view(b, 1, 1, k, n)
    count = mask.sum(-1)
    x = (dots.float() * scale).masked_fill(~mask, -torch.inf)
    x = torch.where(count.unsqueeze(-1) > 0, x, 0.0)
    value = (x.logsumexp(-1) - count.float().clamp_min(1).log()).masked_fill(count == 0, 0)
    return (value * influence.float().transpose(1, 2)[..., None]).sum(2).transpose(1, 2)


@triton.jit
def _reduce(
    DOTS,
    VALID,
    WEIGHT,
    OUT,
    GRAD,
    DX,
    DW,
    H: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    row = tl.program_id(0)
    k = row % K
    h = (row // K) % H
    b = row // (H * K)
    p = tl.arange(0, BLOCK_P)
    j = tl.arange(0, BLOCK_N)
    site = tl.load(VALID + (b * K + k) * N + j, j < N, other=0).to(tl.int1)
    count = tl.sum(site.to(tl.int32), 0)
    live = (p[:, None] < P) & site[None, :]
    # Pointer only. Masked locations may lie beyond the final graph.
    index = ((row // K * P + p[:, None]) * K + k) * N + j[None, :]
    weight = tl.load(WEIGHT + (b * P + p) * H + h, p < P, other=0.0).to(tl.float32)
    x = tl.load(DOTS + index, live, other=0.0).to(tl.float32) * SCALE
    x = tl.where(live, x, -float("inf"))
    peak = tl.max(x, 1)
    peak = tl.where((count > 0) & (p < P), peak, 0.0)
    y = tl.exp(x - peak[:, None])
    denom = tl.where((count > 0) & (p < P), tl.sum(y, 1), 1.0)
    pooled = peak + tl.log(denom) - tl.log(tl.maximum(count, 1).to(tl.float32))
    output = (b * K + k) * H + h
    if BACKWARD:
        grad = tl.load(GRAD + output).to(tl.float32)
        dx = y * ((grad * SCALE * weight) / denom)[:, None]
        tl.store(DX + index, dx, (p[:, None] < P) & (j[None, :] < N))
        tl.store(DW + row * P + p, grad * pooled, p < P)
    else:
        tl.store(OUT + output, tl.sum(weight * pooled, 0))


def _launch(dots, valid, influence, out, grad, dx, dw, scale):
    b, h, p, k, n = dots.shape
    bp, bn = triton.next_power_of_2(p), triton.next_power_of_2(n)
    _reduce[(b * h * k,)](
        dots,
        valid,
        influence,
        out,
        grad,
        dx,
        dw,
        h,
        p,
        k,
        n,
        bp,
        bn,
        scale,
        grad is not None,
        num_warps=8 if bp * bn > 8192 else 4,
    )


class _Evidence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dots, valid, influence, scale):
        b, h, _, k, _ = dots.shape
        out = dots.new_empty((b, k, h), dtype=torch.float32)
        _launch(dots, valid, influence, out, None, None, None, scale)
        ctx.save_for_backward(dots, valid, influence)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad):
        dots, valid, influence = ctx.saved_tensors
        b, h, p, k, _ = dots.shape
        dx = torch.empty_like(dots)
        dw = dots.new_empty((b, h, k, p), dtype=torch.float32)
        _launch(dots, valid, influence, None, grad.contiguous(), dx, dw, ctx.scale)
        return dx, None, dw.sum(2).transpose(1, 2).to(influence.dtype), None


def evidence(dots, valid, influence, scale=1.0):
    """[B,H,P,K,L] dot products, [B,K,L] valid atoms and [B,P,H] weights → FP32 [B,K,H]."""
    b, h, p, k, n = dots.shape
    if (
        valid.shape not in ((b, k, n), (b * k, n))
        or influence.shape != (b, p, h)
        or valid.dtype != torch.bool
        or valid.device != dots.device
        or influence.device != dots.device
    ):
        raise ValueError("different candidate, atom or peak axes")
    if not dots.is_cuda or not (0 < p <= 128 and 0 < n <= 128 and 0 < dots.numel() <= 2**31 - 1):
        return reference(dots, valid, influence, scale)
    return _Evidence.apply(dots.contiguous(), valid.contiguous(), influence.contiguous(), float(scale))
