"""Infer how much of an acquisition can be explained by a candidate.

The unknown foreground odds multiply both the contribution of every measured
path and the integral over every physically possible path. Marginalize them
*after* accumulating a complete bundle. Independent maximization at each peak
would let unrelated fragments evade the opportunity penalty.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import ion_hazard, path_fast, path_fused, path_reader

ARMS = ("latent", "repeat", "combined")


@torch.no_grad()
def coincidences(peaks: Tensor) -> Tensor:
    """Smooth support from other measured ions. Local scan ID is used only for equality."""
    mz, loss, parent, fraction, _, scan, adduct, pol, nce, _ = peaks[..., :10].float().unbind(-1)
    valid = parent > 0
    ce = peaks[..., 10:].float().sum(-1) / nce.clamp_min(1)
    charge = pol * 1.00727647
    differs = scan[:, :, None] != scan[:, None, :]
    live = valid[:, :, None] & valid[:, None, :]
    same = live & ~differs
    other = live & differs
    mode = pol[:, :, None] == pol[:, None, :]
    same_adduct = adduct[:, :, None] == adduct[:, None, :]
    # Variance of two independent measurements, each with 1 mDa and 5 ppm components.
    var = 1e-6 + (5e-6 * mz).square()
    pair = var[:, :, None] + var[:, None, :]
    pvar = 1e-6 + (5e-6 * parent).square()
    loss_pair = pair + pvar[:, :, None] + pvar[:, None, :]
    delta = mz[:, :, None] - mz[:, None, :]
    shift = loss[:, :, None] - loss[:, None, :]
    direct = pair / (pair + delta.square()) * other * mode
    residual = loss_pair / (loss_pair + shift.square()) * other
    neutral = mz - charge
    drift = neutral[:, :, None] - neutral[:, None, :]
    crossed = pair / (pair + drift.square()) * (other & ~mode)
    # Detect complementary charge retention, and isotope companions inside
    # the original scan. Preserve both directions and the measured power.
    complement = loss[:, :, None] - neutral[:, None, :]
    v = pair + pvar[:, :, None]
    echo = v / (v + complement.square()) * live
    isotope = pair / (pair + (delta - 1.00335484).square()) * same
    power = fraction.clamp_min(0).sqrt()[:, None, :]
    energy = (ce[:, None, :] - ce[:, :, None]) / 50
    measured = (nce[:, :, None] > 0) & (nce[:, None, :] > 0)

    def count(x):
        return x.sum(-1).log1p()

    def trend(x, y):
        return (x * y).sum(-1) / (1 + x.sum(-1))

    out = (
        count(direct),
        count(residual),
        count(direct * same_adduct),
        count(residual * same_adduct),
        count(direct * power),
        count(residual * power),
        trend(direct * measured, energy),
        trend(residual * measured, energy),
        trend(direct, delta * (pair + delta.square()).rsqrt()),
        trend(residual, shift * (loss_pair + shift.square()).rsqrt()),
        count(crossed),
        count(echo * same),
        count(echo * other),
        count(isotope),
        count(isotope.transpose(1, 2)),
        count(isotope * power),
    )
    return torch.stack(out, dim=-1)


def cache(peaks: Tensor, *, block=256) -> Tensor:
    """One compact set of acquisition features, shared by every graph and fit."""
    out = torch.empty((*peaks.shape[:2], 16), device=peaks.device, dtype=torch.bfloat16)
    for first in range(0, len(peaks), block):
        out[first : first + block] = coincidences(peaks[first : first + block])
    return out


def integrate(mass: Tensor, area: Tensor, weight: Tensor, scans: Tensor, alpha: Tensor) -> Tensor:
    """Three-point Gaussian quadrature over bundle log yield with a unit background."""
    if alpha.shape != (*area.shape, 3):
        raise ValueError("one yield distribution per graph")
    signal = mass.reshape(*area.shape, -1)
    # Do not materialize a batch x candidates x peaks x latent state tensor.
    counts = weight.sum(-1, keepdim=True)

    def score(a):
        measured = (torch.log1p(signal * a[..., None]) * weight[:, None, :]).sum(-1)
        return measured - counts * torch.log1p(area * a)

    low, mid, high = alpha.unbind(-1)
    # Weights 1/6, 2/3 and 1/6. Center relative to the middle response
    # to avoid subtraction errors for graphs with entirely zero evidence.
    middle = score(mid)
    below, above = score(low) - middle, score(high) - middle
    marginal = torch.logaddexp(torch.logaddexp(below, above), torch.zeros_like(below) + math.log(4))
    return (middle + (marginal - math.log(6))) * scans.clamp_min(1).rsqrt()[:, None]


class Yield(nn.Module):
    """A candidate-independent acquisition state and a monotone opportunity response."""

    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, peaks, area):
        x = ion_hazard.exposure_features(peaks)
        mask = (peaks[:, :, 2:3] > 0).float()
        latent = (self.read(x).float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        center, scale, compensation = latent.unbind(-1)
        # For fixed acquisition, total foreground odds R / (1+R)^t
        # are increasing for every t in (-1, 1), even as t approaches 1.
        mean = 2 * (center[:, None] / 2).tanh() - compensation[:, None].tanh() * area.log1p()
        spread = math.sqrt(3.0) * torch.sigmoid(scale[:, None])
        return torch.stack((mean - spread, mean, mean + spread), -1).exp()


class Reader(path_fused.Reader):
    """Competing primary, chain and cycle channels with shared measurement quality."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown yield model")
        super().__init__("independent")
        self.latent = Yield() if arm in ("latent", "combined") else None
        self.repeat = nn.Linear(16, 16, bias=False) if arm in ("repeat", "combined") else None
        if self.repeat is not None:
            nn.init.zeros_(self.repeat.weight)

    def reliability(self, peaks, neighbors):
        if self.repeat is None or neighbors is None:
            return self.exposure(peaks)
        first, active, read = self.exposure.rule
        base = first(ion_hazard.exposure_features(peaks))
        extra = self.repeat(neighbors.to(base.dtype))
        x = read(active(base + extra)).squeeze(-1).float()
        return 2 * x.sigmoid() * (peaks[:, :, 2] > 0)

    def rates(self, primary, peaks, environment, second):
        b, sides, marks, _, width, n = primary
        state = self.states(sides, environment)
        integral, total, first, _ = self.primary(b, state, width, peaks, marks)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        chain, arc = path_fast.combine_integrals(chain_rate, ring_rate, b, k, len(integral))
        rates = torch.cat((chain_rate, ring_rate))
        hidden = torch.cat((first, ring))
        total = self.secondary_events(total, k, k.link, rates, hidden, second, n)
        return total, (integral + chain + arc).view(-1, width)

    def marginal(self, rates, scans, peaks, neighbors, *, fixed=False):
        total, area = rates
        weight = self.reliability(peaks, neighbors)
        if self.latent is None or fixed:
            return ion_hazard.conditional(total, area, weight, scans)
        return integrate(total, area, weight, scans, self.latent(peaks, area))

    def forward(self, primary, peaks, environment, second, neighbors):
        rates = self.rates(primary, peaks, environment, second)
        return self.marginal(rates, primary[3], peaks, neighbors)
