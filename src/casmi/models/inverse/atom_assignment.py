"""Differentiable ion assignments, keeping parallel candidate addresses adjacent."""

import torch
import triton
import triton.language as tl


def reference(dots, valid, scale):
    b, _, _, k, n = dots.shape
    live = valid.view(b, 1, 1, k, n)
    # Give empty entries a finite partition before erasing them.
    x = (dots.float() * scale).masked_fill(~live, -torch.inf)
    return x.masked_fill(~live.any(-1, keepdim=True), 0.0).softmax(-1).masked_fill(~live, 0.0)


@triton.jit
def _posterior(
    X,
    V,
    D,
    Y,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
    BACK: tl.constexpr,
):
    bh = tl.program_id(0)
    k = tl.program_id(1)
    i = tl.program_id(2) * T + tl.arange(0, T)
    j = tl.arange(0, W)
    site = tl.load(V + (bh // H * K + k) * N + j, j < N, other=0).to(tl.int1)
    ix = ((bh * P + i[:, None]) * K + k) * N + j[None, :]
    live = (i[:, None] < P) & site[None, :]
    x = tl.load(X + ix, live, other=0.0).to(tl.float32)
    if BACK:
        dy = tl.load(D + ix, live, other=0.0).to(tl.float32)
        y = SCALE * x * (dy - tl.sum(x * dy, 1)[:, None])
    else:
        a = tl.where(live, x * SCALE, -float("inf"))
        peak = tl.max(a, 1)
        e = tl.exp(a - tl.where(peak == -float("inf"), 0.0, peak)[:, None])
        y = e / tl.maximum(tl.sum(e, 1), 1.0)[:, None]
    tl.store(Y + ix, y, (i[:, None] < P) & (j[None, :] < N))


def launch(x, sites, scale, grad=None):
    b, h, p, k, n = x.shape
    y = torch.empty_like(x)
    _posterior[(b * h, k, triton.cdiv(p, 32))](
        x, sites, grad, y, scale, h, p, k, n, 32, triton.next_power_of_2(n), grad is not None, num_warps=2
    )
    return y


class Assignment(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dots, valid, scale):
        if dots.shape[0] * dots.shape[3] * dots.shape[4] != valid.numel() or dots.numel() >= 2**31:
            raise ValueError("invalid site extent")
        valid = valid.contiguous()
        y = launch(dots.contiguous(), valid, scale)
        ctx.save_for_backward(y, valid)
        ctx.scale = scale
        return y

    @staticmethod
    def backward(ctx, grad):
        y, valid = ctx.saved_tensors
        return launch(y, valid, ctx.scale, grad.contiguous()), None, None
