"""Apply a low-rank precision matrix to repeated evidence from related products."""

import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _solve(A, B, X, K: tl.constexpr, N: tl.constexpr):
    batch = tl.program_id(0)
    i = tl.arange(0, N)
    at = batch * K * K + i[:, None] * K + i[None, :]
    live = i < K
    a = tl.load(A + at, live[:, None] & live[None, :], 0.0)
    x = tl.load(B + batch * K + i, live, 0.0)
    # Gauss-Jordan elimination. Each principal Schur complement has
    # eigenvalues >= 1 because the input is I + D D^T.
    for j in range(K):
        pivot = i == j
        column = tl.sum(tl.where(pivot[None, :], a, 0.0), 1)
        row = tl.sum(tl.where(pivot[:, None], a, 0.0), 0)
        denom = tl.sum(tl.where(pivot, column, 0.0), 0)
        rhs = tl.sum(tl.where(pivot, x, 0.0), 0)
        v = column / denom
        x = tl.where(pivot, rhs / denom, x - v * rhs)
        a = tl.where(pivot[:, None], row[None, :] / denom, a - v[:, None] * row[None, :])
    tl.store(X + batch * K + i, x, live)


def solve_spd(a, b):
    k = a.shape[-1]
    if not 0 < k <= 32 or a.dtype != torch.float32 or b.dtype != a.dtype or not a.is_cuda:
        raise ValueError("expected small fp32 GPU system")
    out = torch.empty_like(b, memory_format=torch.contiguous_format)
    _solve[(out.numel() // k,)](
        a.contiguous(), b.contiguous(), out, k, triton.next_power_of_2(k), num_warps=1
    )
    return out


class SmallSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gram, rhs):
        x = solve_spd(gram, rhs)
        ctx.save_for_backward(gram, x)
        return x

    @staticmethod
    def backward(ctx, grad):
        gram, x = ctx.saved_tensors
        v = solve_spd(gram, grad)
        return -v * x.transpose(-2, -1), v


def reweight(features, probability, exposure, diagonal=False):
    """features B,H,K,P. probability B,K. exposure B,H,P. Compute in FP32 or FP64."""
    mass = probability[:, None, :, None]
    root = exposure.clamp_min(1e-16).sqrt()
    centered = features - (mass * features).sum(2, keepdim=True)
    # Clamp before square rooting to keep the derivative finite on masked candidates.
    scale = mass.clamp_min(1e-16).sqrt().masked_fill(mass == 0, 0.0)
    d = centered * scale * root[:, :, None, :]
    if diagonal:
        return exposure / (1.0 + d.square().sum(2))
    dt = d.transpose(-1, -2)
    reg = torch.eye(d.shape[-2], device=d.device, dtype=d.dtype)
    gram = d @ dt + reg
    rhs = d @ root.unsqueeze(-1)
    correction = (
        SmallSolve.apply(gram, rhs)
        if gram.is_cuda and gram.dtype == torch.float32
        else torch.linalg.solve(gram, rhs)
    )
    return root * (root - (dt @ correction).squeeze(-1))


class Competition(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Linear(128, 4, bias=False)
        self.read = nn.Sequential(
            nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 8, bias=False)
        )
        with torch.no_grad():
            self.read[-1].weight[:4].mul_(0.15)

    def forward(self, field, probe, influence, score, live, controls=False):
        b, k, p, c = field.shape
        uniform = live.float() / live.sum(1, keepdim=True).clamp_min(1)
        posterior = (score * 0.5).masked_fill(~live, -1e6).softmax(1) * live
        pool = (torch.stack((uniform, posterior), 1) @ field.flatten(2)).view(b, 2, p, c)
        cues = torch.cat((self.channel(probe.flatten(2)), (1 + influence * p).log()), -1).to(field.dtype)
        x = torch.cat(
            (field, field - pool[:, :1], field - pool[:, 1:], cues[:, None].expand(-1, k, -1, -1)), -1
        )
        raw, signature = self.read(x).chunk(2, dim=-1)
        with torch.autocast(device_type=field.device.type, enabled=False):
            bids = raw.float().permute(0, 3, 1, 2)
            features = 4 * signature.float().permute(0, 3, 1, 2).tanh()
            exposure = influence.float().transpose(1, 2)

            def price(weight):
                return score + 8 * (bids * weight[:, :, None]).sum((1, 3))

            joint = price(reweight(features, posterior, exposure))
            if not controls:
                return (joint,)
            return (
                joint,
                price(exposure),
                price(reweight(features, uniform, exposure)),
                price(reweight(features, posterior, exposure, True)),
            )
