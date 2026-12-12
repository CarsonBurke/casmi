"""Learn how one product ion corroborates another across a whole structure search."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def propagate(weights, hidden):
    """A shared ion-to-ion map, with separate payloads for every molecule."""
    b, k, p, c = hidden.shape
    heads = weights.size(1)
    values = hidden.view(b, k, p, heads, -1).permute(0, 3, 2, 1, 4).flatten(3)
    return (weights @ values).view(b, heads, p, k, -1).permute(0, 3, 2, 1, 4).reshape(b, k, p, c)


class ReactionGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(128, 2 * 4 * 32, bias=False)
        # 8 physical periods for each of two mass coordinates.
        self.register_buffer("frequency", 2 * math.pi / torch.logspace(math.log10(0.02), math.log10(512), 8))

    def forward(self, probe, query, phase=True):
        b, p = probe.shape[:2]
        q, k = self.project(probe.flatten(2)).view(b, p, 2, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.layer_norm(q, (32,))
        k = F.layer_norm(k, (32,))
        if phase:
            angle = (query[:, :, None, :2, None] * self.frequency).flatten(-2).transpose(1, 2)
            cos, sin = angle.cos(), angle.sin()
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        return (q @ k.transpose(-1, -2) * 32**-0.5).float().softmax(-1)


class Transport(nn.Module):
    """Deposit event evidence, transport it along spectral edges, then adjudicate."""

    def __init__(self):
        super().__init__()
        self.graph = ReactionGraph()
        self.query = nn.Linear(128, 4, bias=False)
        self.deposit = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        self.judge = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4, bias=False))
        with torch.no_grad():
            self.judge[-1].weight.mul_(0.15)

    def forward(self, field, probe, query, influence, score, live, controls=False):
        b, k, p, c = field.shape
        uniform = live.float() / live.sum(1, keepdim=True).clamp_min(1)
        likely = (score * 0.5).masked_fill(~live, -1e6).softmax(1) * live
        pool = (torch.stack((uniform, likely), 1) @ field.flatten(2)).view(b, 2, p, c)
        cues = torch.cat((self.query(probe.flatten(2)), (influence * p).log1p()), -1).to(field.dtype)
        x = torch.cat(
            (field, field - pool[:, :1], field - pool[:, 1:], cues[:, None].expand(-1, k, -1, -1)), -1
        )
        state = self.deposit(x)

        def aggregate(context):
            delta = self.judge(torch.cat((state, context), -1))
            return score + 8 * (delta * influence[:, None]).sum((2, 3))

        joint = aggregate(propagate(self.graph(probe, query), state))
        if not controls:
            return (joint,)
        return joint, score, aggregate(propagate(self.graph(probe, query, False), state)), aggregate(state)


def decision(scores, valid, reject):
    """Append the outside option. Equal per-item energies leave rejection at even odds."""
    count = valid.sum(1).clamp_min(1)
    return torch.cat((scores.masked_fill(~valid, -1e6), (reject + count.float().log())[:, None]), 1)
