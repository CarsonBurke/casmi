"""Charge distributions learned under matched interventions on observed fragment assignments."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import charge_flux, charge_reader, path_kernels, trajectory_site


def opposite(x):
    return x.view(-1, 2, x.size(1)).flip(1).reshape_as(x)


def comparison(pred, counts, scores, groups, target, top=8):
    """Score the swap only at true subprecursor contacts shared at the same two multiplicities."""
    y = target[:, None]
    valid = groups == groups.gather(1, y)
    candidate = torch.arange(scores.size(1), device=scores.device)[None]
    rivals = valid & (candidate != y)
    base = scores.masked_fill(~rivals, -torch.inf)
    picked = base.topk(top, dim=1).indices
    rows = torch.arange(len(target), device=scores.device)[:, None]
    contact = counts[rows, y]
    same = (counts[rows, picked] == contact).all(-1) & (contact > 0).any(-1)
    keep = (same.sum(-1) >= 2) & rivals.gather(1, picked)
    diff = pred[rows, y] - pred[rows, picked]
    strength = same.sum(-1).float().clamp_min(1).rsqrt()
    margin = (diff * same).sum(-1) * strength
    pair = (F.softplus(-margin) * keep).sum(1) / keep.sum(1).clamp_min(1)
    return pair, keep.sum(1)


def loss(signal, counts, scores, groups, target, *, top=8):
    opportunities = (counts > 0).any(-1)
    scale = opportunities.sum(-1).clamp_min(1).float().rsqrt()
    delta = signal.sum(-1) * scale
    same = groups == groups.gather(1, target[:, None])
    odds = (scores + delta).masked_fill(~same, -torch.inf)
    nll = F.cross_entropy(odds, target, reduction="none")
    first = (odds.argmax(-1) == target).float()
    pair, seen = comparison(signal, counts, scores, groups, target, top)
    rows = torch.arange(len(target), device=scores.device)
    gain = signal[rows, target]
    present = opportunities[rows, target]
    side = (F.softplus(-gain) * present).sum(-1) / present.sum(-1).clamp_min(1)
    return torch.stack((nll, first, pair, side, (seen > 0).float(), seen.float()))


def enrichment(flux, fraction):
    """Retained and complementary occupancy relative to atom fractions, 10% mobile."""
    part = fraction.float()[:, None]
    keep = 0.9 * flux / part.clamp_min(1 / 128)
    lose = -0.9 * flux / (1 - part).clamp_min(1 / 128)
    return keep.clamp_min(-0.9).log1p(), lose.clamp_min(-0.9).log1p()


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph = trajectory_site.Propagation()
        self.site = nn.Linear(16, charge_flux.HEADS, bias=False)
        self.charge = nn.Linear(12, 32, bias=False)
        self.environment = nn.Linear(16, 32, bias=False)
        self.carrier = nn.Linear(14, 32)
        self.response = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.response.weight)

    def activation(self, latent, fields, fields_back, ratio, marks, degree, mode):
        fwd, rev = enrichment(fields[:, :4], ratio)
        local = fields[:, 4:] / degree
        leaving = fields_back[:, 4:] / degree
        if mode == "no_charge":
            fwd = rev = torch.zeros_like(fwd)
            local = leaving = torch.zeros_like(local)
        # A difference in the immediate chemical environment changes the effect of retention.
        direction = self.environment(latent / degree)
        if mode == "no_environment":
            direction = torch.zeros_like(direction)
        condition = self.carrier(charge_reader.transport(marks))
        keep = self.charge(torch.cat((fwd, local, leaving), 1)) + direction
        lose = self.charge(torch.cat((rev, leaving, local), 1)) - direction
        h = F.silu(condition + keep) - F.silu(condition + lose)
        return self.response(h).squeeze(-1).float()

    def forward(self, graph, tree, one, two, peaks, first, second, ratio1, ratio2, *, mode="full"):
        if mode not in ("full", "displaced", "no_environment", "no_charge"):
            raise ValueError("unknown carrier intervention")
        state = self.graph(graph)
        logits = self.site(state)
        fields = charge_flux.integrate(logits, tree, displaced=mode == "displaced")
        latent = state - opposite(state)
        back = opposite(fields)
        ix = one.edge * 2 + one.hit[:, 2].int()
        link = two.link
        a = self.activation(
            path_kernels.gather(latent, ix),
            path_kernels.gather(fields, ix),
            path_kernels.gather(back, ix),
            ratio1,
            first,
            1,
            mode,
        )
        b = self.activation(
            path_kernels.pair_sum(latent, link),
            path_kernels.pair_sum(fields, link),
            path_kernels.pair_sum(back, link),
            ratio2,
            second,
            2,
            mode,
        )
        total = len(peaks) * 128 * 96

        def pool(index, value, live):
            z = path_kernels.pool(index, torch.stack((value, torch.ones_like(value)), 1), total, live.float())
            return z.view(len(peaks), 128, 96, 2).unbind(-1)

        x, n = pool(one.candidate.index_select(0, one.edge) * 96 + one.hit[:, 0].int(), a, one.hit_live)
        y, m = pool(two.candidate * 96 + two.hit[:, 0].int(), b, two.hit_live)
        active = (peaks[:, None, :, 1] > 1) & (peaks[:, None, :, 0] > 0)
        counts = torch.stack((n, m), -1) * active[..., None]
        weight = 0.5 + 2 * peaks[:, None, :, 3].sqrt()
        mean = (x + 0.5 * y) / (n + 0.5 * m).clamp_min(0.5)
        signal = weight * active * 3 * (mean / 3).tanh()
        return signal, counts
