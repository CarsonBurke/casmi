from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from casmi.rival import RivalPosterior


def _select_route(values, generated):
    return torch.where(generated, values[:, 1:2], values[:, :1])


def _log_normalizer(scores, masks):
    masked = scores[:, None].masked_fill(~masks, torch.finfo(scores.dtype).min)
    return masked.logsumexp(-1).masked_fill(~masks.any(-1), 0)


class ChannelComparison(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.log_precision = nn.Parameter(torch.zeros(3))
        self.calibrate = nn.Sequential(nn.Linear(72, width), nn.SiLU(), nn.Linear(width, 27))
        nn.init.zeros_(self.calibrate[-1].weight)
        nn.init.zeros_(self.calibrate[-1].bias)

    def forward(self, x, evidence, masks, generated):
        axes = torch.stack((x[..., 0], x[..., 2], x[..., 3] + x[..., 4]), dim=1)
        logits = axes * self.log_precision.exp()[:, None]
        allowed = masks[:, :, None, :]
        masked = logits[:, None].masked_fill(~allowed, torch.finfo(logits.dtype).min)
        weights = masked.softmax(-1).masked_fill(~allowed, 0).flatten(1, 2)
        z = torch.cat((x[..., :5], evidence[..., None]), dim=-1)
        centers = torch.bmm(weights, z)
        agreement = torch.bmm(weights, weights.transpose(1, 2))
        state = torch.cat((centers, agreement), dim=-1).flatten(1)
        params = self.calibrate(state).float()
        center = torch.where(generated[..., None], centers[:, 3:4], centers[:, :1]).float()
        diff = z - center
        slopes = torch.where(generated[..., None], params[:, None, 12:24], params[:, None, :12])
        correction = (diff * slopes[..., :6] + diff.abs() * slopes[..., 6:]).sum(-1)
        return correction, params[:, 24:]


class RivalPosteriorV2(RivalPosterior):
    def __init__(self, width: int = 64):
        super().__init__(width)
        self.fragment_logit = nn.Parameter(torch.zeros(()))
        self.penalty_logit = nn.Parameter(torch.tensor(-math.log(3.0)))
        self.comparison = ChannelComparison(width)

    def reference_score(self, u):
        similarity = torch.lerp(u[..., 0], u[..., 1], self.fragment_logit.sigmoid())
        log_support = u[..., 2]
        remaining = torch.log1p(torch.expm1(log_support) * (1 - similarity.square()))
        gain = log_support - remaining
        return F.softplus(self.log_strength) * (gain - self.penalty_logit.sigmoid() * log_support)

    def forward(
        self, x, generated, valid, contrast, signed_reference=False, separate=True, bayes_update=False
    ):
        def switch(value):
            return x.new_tensor(value, dtype=torch.bool) if isinstance(value, bool) else value

        signed, separate, late = map(switch, (signed_reference, separate, bayes_update))
        u = x[..., 5:8]
        full = self.evidence(x[..., :8].contiguous())
        blind = self.evidence(torch.cat((x[..., :5], torch.zeros_like(u)), dim=-1))
        raw_score = self.spectral(full).squeeze(-1).float() + x[..., 0]
        blind_score = self.spectral(blind).squeeze(-1).float() + x[..., 0]
        evidence = torch.where(signed, blind_score + self.reference_score(u), raw_score)

        h = torch.where(signed | late, blind.detach(), full.detach())
        base = torch.where(late, blind_score.detach(), evidence.detach())
        ctx = self.context(torch.cat((h, x[..., 8:], generated[..., None].float()), dim=-1))
        local = base + self.local(ctx).squeeze(-1).float()
        masks = torch.stack((valid & ~generated, valid & generated), dim=1)
        allowed = masks.repeat_interleave(4, dim=1)
        logits = self.select(ctx).transpose(1, 2).float() + local[:, None, :]
        weights = logits.masked_fill(~allowed, torch.finfo(torch.float32).min).softmax(-1)
        bank = torch.bmm(weights.masked_fill(~allowed, 0).to(ctx.dtype), ctx)
        state = self.read(bank.flatten(1))
        interaction = self.message(ctx * state[:, None, :]).squeeze(-1).float()
        adjust, odds = self.comparison(x, base, masks, generated)
        local = local + interaction + adjust * contrast

        change = evidence.detach() - base
        scores = local + change
        routed, outside = self._route(scores, base, h, masks, generated)
        log_ratio = _log_normalizer(evidence.detach(), masks) - _log_normalizer(base, masks)
        routed = routed + _select_route(log_ratio + odds[:, :2] * contrast, generated)
        scores = torch.where(separate, routed, scores)
        outside = torch.where(separate, outside + odds[:, 2:] * contrast, self.outside(state).float())
        return scores.masked_fill(~valid, -torch.inf), evidence.masked_fill(~valid, -torch.inf), outside
