"""Keep a normalized atom partition for every peak instead of reducing over ions."""

import torch
import triton
import triton.language as tl


def reference(x, valid, scale):
    b, h, p, k, n = x.shape
    mask = valid.view(b, 1, 1, k, n)
    v = (x.float() * scale).masked_fill(~mask, -torch.inf)
    live = mask.any(-1)
    part = v.masked_fill(~live[..., None], 0.0).logsumexp(-1)
    return (part - mask.sum(-1).clamp_min(1).float().log()).masked_fill(~live, 0.0).permute(0, 3, 2, 1)


@triton.jit
def _partition(
    X,
    V,
    Y,
    G,
    D,
    H: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    BACK: tl.constexpr,
):
    bh = tl.program_id(0)
    k = tl.program_id(1)
    p = tl.program_id(2) * T + tl.arange(0, T)
    n = tl.arange(0, W)
    graph = bh // H * K + k
    site = tl.load(V + graph * N + n, n < N, other=0).to(tl.int1)
    ix = ((bh * P + p[:, None]) * K + k) * N + n[None, :]
    dest = (graph * P + p) * H + bh % H
    mask = (p[:, None] < P) & site[None, :]
    logit = tl.load(X + ix, mask, other=0.0).to(tl.float32) * S
    z = tl.where(mask, logit, -float("inf"))
    high = tl.max(z, 1)
    high = tl.where(high == -float("inf"), 0.0, high)
    e = tl.exp(z - high[:, None])
    total = tl.maximum(tl.sum(e, 1), 1.0)
    if BACK:
        dy = tl.load(G + dest, p < P, other=0.0)
        tl.store(D + ix, e * (S * dy / total)[:, None], (p[:, None] < P) & (n[None, :] < N))
    else:
        count = tl.maximum(tl.sum(site.to(tl.int32), 0), 1)
        tl.store(Y + dest, high + tl.log(total / count), p < P)


def launch(x, valid, scale, grad=None):
    b, h, p, k, n = x.shape
    result = x.new_empty((b, k, p, h), dtype=torch.float32) if grad is None else torch.empty_like(x)
    _partition[(b * h, k, triton.cdiv(p, 32))](
        x,
        valid,
        result,
        grad,
        result,
        h,
        p,
        k,
        n,
        32,
        triton.next_power_of_2(n),
        scale,
        grad is not None,
        num_warps=2,
    )
    return result


class Partition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, valid, scale):
        b, h, p, k, n = x.shape
        if valid.shape != (b * k, n) or x.numel() >= 2**31 or valid.dtype != torch.bool:
            raise ValueError("unaligned partition")
        x, valid = x.contiguous(), valid.contiguous()
        ctx.save_for_backward(x, valid)
        ctx.scale = scale
        return launch(x, valid, scale)

    @staticmethod
    def backward(ctx, grad):
        x, valid = ctx.saved_tensors
        return launch(x, valid, ctx.scale, grad.contiguous()), None, None
