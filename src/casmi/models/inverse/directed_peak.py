"""Directed site odds under competing explanations of the same acquisition."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import product_power
from casmi.inverse.peak_graph_competition import Block


def normalized(prices, groups, delta):
    """Change the conditional isomer distribution, preserving every formula's probability."""
    same = groups[:, None] == groups[:, :, None]

    def partition(z):
        return z[:, None].masked_fill(~same, -torch.inf).logsumexp(2)

    updated = prices + delta
    return (updated + (partition(prices) - partition(updated))).masked_fill(groups < 0, 0)


def competing(groups, target):
    """Targets are physical FIT slots. All competitors must share the retained formula."""
    return groups == groups.gather(1, target[:, None])


def measurements(ions):
    """Acquisition covariates for the forward channel. No scan IDs, abundances or nominal lookups."""
    mz, loss, pmz, _, _, scan, _, polarity, nce, nscan = ions[..., :10].unbind(-1)
    valid = mz > 0
    same = scan[:, :, None] == scan[:, None]
    close = (mz[:, :, None] - mz[:, None]).abs() <= 0.005
    recurring = (close & ~same & valid[:, None]).sum(-1).float()
    complement = ((loss[:, :, None] - mz[:, None]).abs() <= 0.01) & valid[:, None]
    real = torch.stack(
        (
            mz / 500,
            loss / 500,
            pmz / 500,
            mz / pmz.clamp_min(1),
            polarity,
            nce / 3,
            nscan.log1p(),
            recurring.log1p(),
            complement.sum(-1).float().log1p(),
            (same & valid[:, None]).sum(-1).float().log1p(),
        ),
        -1,
    )
    # A mass defect and low harmonics expose elemental effects without a learned global ID.
    phase = torch.stack((ions[..., :3] * torch.pi * 2, ions[..., :3] * torch.pi * 4), -1)
    field = torch.cat((real, ions[..., 10:] / 50, phase.sin().flatten(2), phase.cos().flatten(2)), 2)
    return field, same, valid


def conditional_power(power, acquisition):
    # The same yield support as the original acquisition allocation.
    return acquisition.score((3 * (power / 3).tanh()).expm1())


class Reader(nn.Module):
    """Each peak attends to its acquisition, then reads the roots of that peak alone."""

    def __init__(self, width=192, depth=4):
        super().__init__()
        self.carrier = nn.Embedding(22, 16)
        nn.init.zeros_(self.carrier.weight)
        self.observation = nn.Sequential(nn.Linear(44, width), nn.LayerNorm(width))
        self.layers = nn.ModuleList(Block(width, depth) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.site = nn.Linear(32, 64, bias=False)
        self.count = nn.Linear(2, 64, bias=False)
        self.context = nn.Sequential(nn.Linear(64, 64, bias=False), nn.SiLU(), nn.Linear(64, 64, bias=False))
        self.outputs = nn.Linear(64, 8, bias=False)
        nn.init.zeros_(self.outputs.weight)

    def forecast(self, ions, sites, count):
        x, same, valid = measurements(ions)
        carrier = self.carrier(ions[..., 6].long())
        h = self.observation(torch.cat((x, carrier), -1))
        bias = same.to(h.dtype).masked_fill(~valid[:, None], -torch.inf)[:, None]
        for layer in self.layers:
            h = layer(h, bias)
        # Only the admitted contact chemistry differs between rival hypotheses.
        local = self.site(sites.flatten(-2)) + self.count(count) + self.head(h)[:, None]
        local = F.silu(local)
        return self.outputs(local + self.context(local)).float()

    def forward(self, ions, sites, count, marks, *, mode="full"):
        if mode not in ("full", "no_sites", "no_power"):
            raise ValueError("unsupported contact intervention")
        terms = self.forecast(ions, torch.zeros_like(sites) if mode == "no_sites" else sites, count)
        power, direct, observed, foreground, interaction, strong, weak, curved = terms.unbind(-1)
        scans = ions[..., 9].amax(1)
        allocation = product_power.Allocation(ions, scans)
        value = conditional_power(power, allocation)
        active = (ions[..., 0] > 0)[:, None]
        support = count.sum(-1) > 0
        relative = allocation.observed[:, None]
        response = (direct + foreground * marks + curved * (-marks).expm1()) * active
        if mode != "no_power":
            fraction = ions[:, None, :, 3]
            response = response + (observed + interaction * marks) * relative
            response = response + strong * fraction.sqrt() + weak * fraction
        direct_cost = (response * support).sum(2) / active.sum(2).float().sqrt()
        score = direct_cost if mode == "no_power" else direct_cost + value
        return score, value
