"""A proper reciprocal-rank score with smooth boundaries in log-odds space.

For each cutoff, the report q determines x maximizing sum(q*g(x)) subject
to sum(x) = cutoff. The observed utility g(x_true) is therefore proper.
g'(x) is proportional to the inverse odds raised to 1/r. The KKT solution
is a sigmoid with a single threshold. Use its exact implicit derivative.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable


def integral(r: int) -> float:
    return math.pi / (r * math.sin(math.pi / r))


def reward(distance: Tensor, r: int) -> Tensor:
    """Closed form of the normalized integral, x = sigmoid(r * distance)."""
    u = (-distance.abs()).exp()
    positive = distance >= 0
    if r == 2:
        angle = torch.atan(u)
        angle = torch.where(positive, math.pi / 2 - angle, angle)
        return (angle + u / (1 + u.square())) / integral(r)
    if r != 4:
        raise ValueError("only r=2 and r=4 have implemented antiderivatives")
    # For t=exp(distance), integral = t^3/(1+t^4) + int_0^t v^2/(1+v^4) dv.
    # Express all terms in u=min(t,1/t) to keep both tails finite.
    v = u.square()
    a = math.sqrt(2.0) * u
    angle = torch.atan2(a, torch.where(positive, v - 1, 1 - v))
    rational = torch.where(positive, u, v * u) / (1 + v.square())
    return (angle - torch.atanh(a / (1 + v))) / math.pi + rational / integral(r)


@triton.jit
def _bisect(ORDERED, T, N: tl.constexpr, BLOCK: tl.constexpr, R: tl.constexpr, EXTENT: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    j = tl.arange(0, BLOCK)
    # Last place and undersubscribed menus always award full credit.
    z = tl.load(ORDERED + N * row + j, j < N, -float("inf"))
    a = tl.load(ORDERED + N * row + slot)
    b = tl.load(ORDERED + N * row + slot + 1, slot + 1 < N, -float("inf"))
    valid = b > -float("inf")
    mid = tl.where(valid, (a + b) * 0.5, 0.0)
    upper = j <= slot
    # Sum the top-k exclusion probabilities with the opposite sign to the
    # trailing inclusion probabilities. Subtracting two totals near k loses
    # all useful precision when the best candidates are well separated.
    half = EXTENT
    for _ in tl.static_range(20):
        s = tl.where(upper, mid - z, z - mid) * R
        p = 1.0 / (1.0 + tl.exp(-s))
        excess = tl.sum(tl.where(upper, -p, p), 0)
        half = half * 0.5
        mid += tl.where(excess > 0, half, tl.where(excess < 0, -half, 0.0))
    tl.store(T + row * tl.num_programs(1) + slot, tl.where(valid, mid, -float("inf")))


def thresholds(z: Tensor, r: int, cutoff: int) -> Tensor:
    batch, n = z.shape
    levels = min(n, cutoff)
    ordered = z.sort(dim=1, descending=True).values.contiguous()
    extent = math.log(n + 1) / r
    if z.is_cuda and z.dtype == torch.float32 and batch:
        out = z.new_empty((batch, levels))
        with torch.cuda.device(z.device):
            _bisect[(batch, levels)](ordered, out, n, triton.next_power_of_2(n), r, extent, num_warps=1)
        return out
    # Work around the same adjacent logit midpoint. Summing positive and
    # negative leakage avoids cancellation even for probabilities near 1.
    ranks = torch.arange(1, levels + 1, device=z.device)
    top = torch.arange(n, device=z.device)[None, :] < ranks[:, None]
    edges = torch.nn.functional.pad(ordered, (0, 1), value=-torch.inf)
    mid = (edges[:, :levels] + edges[:, 1 : levels + 1]) * 0.5
    active = mid.isfinite()
    mid = torch.where(active, mid, 0)
    for _ in range(52):
        relative = r * (ordered[:, None] - mid.unsqueeze(2))
        residual = torch.where(top, -torch.sigmoid(-relative), torch.sigmoid(relative)).sum(2)
        extent *= 0.5
        mid += extent * residual.sign()
    return mid.masked_fill(~active, -torch.inf)


class _Award(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, target: Tensor, r: int, cutoff: int) -> Tensor:
        t = thresholds(z, r, cutoff)
        n = z.size(1)
        levels = t.size(1)
        y = target.clamp(0, n - 1).long()[:, None]
        current = z.gather(1, y)
        reached = (target[:, None] >= 0) & (target[:, None] < n) & current.isfinite()
        valid = t.isfinite() & reached
        k = torch.arange(1, levels + 1, device=z.device, dtype=z.dtype)
        prize = (1 / k) - (k < levels) / (k + 1)
        # d = +/- infinity denotes zero or unit credit, with no gradient.
        d = torch.where(reached, current - t, -torch.inf)
        value = (reward(d, r) * prize).sum(1)
        dx = torch.where(valid, d, 0)
        v = -r * dx.abs()
        slope = (r / integral(r)) * (v - dx).exp() / (1 + v.exp()).square()
        scale = slope * valid * prize
        # dt/dz_j is the share of the total sigmoid derivative due to j.
        distance = z[:, None] - torch.where(valid, t, 0)[:, :, None]
        u = (-r * distance.abs()).exp()
        sensitivity = u / (1 + u).square()
        denom = sensitivity.sum(2).clamp_min(torch.finfo(z.dtype).tiny)
        gradient = -(sensitivity * (scale / denom)[:, :, None]).sum(1)
        gradient.scatter_add_(1, y, scale.sum(1, keepdim=True))
        ctx.save_for_backward(gradient)
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        (gradient,) = ctx.saved_tensors
        return gradient * upstream[:, None], None, None, None


def award(z: Tensor, targets: Tensor, *, r: int = 2, cutoff: int = 25) -> Tensor:
    """Per-owner utility. Use −inf for padding and candidate count for a miss."""
    if (
        z.ndim != 2
        or z.size(1) < 1
        or targets.shape != (len(z),)
        or z.dtype not in (torch.float32, torch.float64)
        or targets.dtype not in (torch.int64, torch.int32)
        or targets.device != z.device
        or r not in (2, 4)
        or cutoff < 1
    ):
        raise ValueError("invalid ranking input")
    return _Award.apply(z, targets, r, cutoff)
