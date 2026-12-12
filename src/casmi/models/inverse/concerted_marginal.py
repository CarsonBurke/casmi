"""Evidence for one fragmentation state across an acquisition.

Each row compares the same measurements under eight positive reallocations
of the same chemical rates. The mean response gives the one-ion evidence.
A correction computed at fixed mean measures their joint compatibility.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

STATES = 8


def reference(mass: Tensor, area: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Independent baseline and joint correction. Includes the unit background."""
    a, s = 1 + area, 1 + mass
    prior = a / a.sum(-1, keepdim=True)
    mean = s.mean(-1)
    independent = ((mean.log() - a.mean(-1, keepdim=True).log()) * weight[:, None]).sum(-1)
    prob = s / s.sum(-1, keepdim=True)
    rho = weight[:, None, :, None] * 0.5
    factors = (1 - rho) + rho * (prob / prior[:, :, None])
    joint = (prior.log() + factors.log().sum(-2)).logsumexp(-1)
    return independent, joint


@triton.jit
def _reduce(
    S,
    A,
    W,
    OUT,
    DC,
    DS,
    DA,
    DW,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
):
    # Retain only the mass, opportunity and reliability matrices for the
    # adjoint. Recompute the posterior with one program for each candidate.
    i = tl.program_id(0)
    u = tl.arange(0, P)
    j = tl.arange(0, K)
    offset = i * K * N + u[:, None] * K + j[None, :]
    s = 1.0 + tl.load(S + offset, u[:, None] < N, 0.0)
    a = 1.0 + tl.load(A + i * K + j)
    w = tl.load(W + (i // WIDTH) * N + u, u < N, 0.0)
    sum_s = tl.sum(s, 1)
    sum_a = tl.sum(a, 0)
    prior = a / sum_a
    state = s / sum_s[:, None]
    r = state / prior[None, :]
    rho = 0.5 * w
    f = (1.0 - rho[:, None]) + rho[:, None] * r
    lp = tl.log(prior) + tl.sum(tl.log(f), 0)
    pivot = tl.max(lp, 0)
    unnorm = tl.exp(lp - pivot)
    norm = tl.sum(unnorm, 0)
    base = tl.log(sum_s / sum_a)
    if DC is None:
        tl.store(OUT + i, tl.sum(w * base, 0) + (pivot + tl.log(norm)))
    else:
        delta = tl.load(DC + i)
        posterior = unnorm / norm
        # Conditional contribution of each observation and state to the
        # derivative wrt log r. Subtract its expectation for each softmax.
        g = posterior[None, :] * (rho[:, None] * r / f)
        row = tl.sum(g, 1)
        col = tl.sum(g, 0)
        ds = (w - row)[:, None] / sum_s[:, None] + g / s
        da = (posterior - prior - col) / a + tl.sum(row - w, 0) / sum_a
        dw = base + 0.5 * tl.sum(posterior[None, :] * ((r - 1.0) / f), 1)
        tl.store(DS + offset, ds * delta, u[:, None] < N)
        tl.store(DA + i * K + j, da * delta)
        tl.store(DW + i * N + u, dw * delta, u < N)


class _Marginal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, a, w):
        ctx.save_for_backward(s, a, w)
        batch, width, n, k = s.shape
        out = s.new_empty((batch, width))
        with torch.cuda.device(s.device):
            _reduce[(batch * width,)](
                s,
                a,
                w,
                out,
                None,
                None,
                None,
                None,
                width,
                n,
                triton.next_power_of_2(n),
                k,
                num_warps=4,
            )
        return out

    @staticmethod
    def backward(ctx, dc):
        s, a, w = ctx.saved_tensors
        batch, width, n, k = s.shape
        ds, da, dw = torch.empty_like(s), torch.empty_like(a), w.new_empty((batch, width, n))
        with torch.cuda.device(s.device):
            _reduce[(batch * width,)](
                s,
                a,
                w,
                None,
                dc.contiguous(),
                ds,
                da,
                dw,
                width,
                n,
                triton.next_power_of_2(n),
                k,
                num_warps=4,
            )
        return ds, da, dw.sum(1)


def evidence(mass: Tensor, area: Tensor, weight: Tensor) -> Tensor:
    if (
        area.ndim != 3
        or weight.ndim != 2
        or mass.ndim != 4
        or mass.shape != (*area.shape[:2], weight.shape[1], STATES)
        or area.shape[2] != STATES
        or len(weight) != len(area)
        or not 0 < weight.shape[1] <= 128
        or not 0 < mass.numel() < 2**30
        or mass.device != area.device
        or mass.device != weight.device
        or area.dtype != mass.dtype
        or area.dtype != weight.dtype
        or mass.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("misaligned latent responses")
    if mass.is_cuda and mass.dtype == torch.float32:
        return _Marginal.apply(mass.contiguous(), area.contiguous(), weight.contiguous())
    base, joint = reference(mass, area, weight)
    return base + joint
