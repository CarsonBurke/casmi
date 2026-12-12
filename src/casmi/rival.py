"""Set posterior for a fixed reach experiment. No query labels or slot positions as features."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RivalPosterior(nn.Module):
    """Read rival evidence in O(candidates), keeping spectral evidence independently trainable.

    Eight learned attention heads choose representatives of the distribution over explanations.
    A query-specific interaction with that distribution adjusts each candidate's local odds.
    The outside event is trained on misses; it never consumes an issued rank.
    """

    def __init__(self, width: int = 64):
        super().__init__()
        self.evidence = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.spectral = nn.Linear(width, 1)
        self.context = nn.Sequential(
            nn.Linear(width + 9, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.local = nn.Linear(width, 1)
        self.select = nn.Linear(width, 8)
        self.read = nn.Sequential(nn.Linear(8 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.message = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.outside = nn.Linear(width, 1)
        self.log_strength = nn.Parameter(torch.tensor(4.0))
        self.route = nn.Sequential(nn.Linear(2 * (width + 2), width), nn.SiLU(), nn.Linear(width, 3))

    def _route(self, scores, evidence, h, masks, generated):
        """Estimate P(source | spectrum) separately from P(key | source, context).

        The two conditional distributions each sum to one for supported routes.
        No popularity or source-mass gradient enters the spectral trunk. Empty
        routes get no candidate probability, including on single-source queries.
        """
        floor = torch.finfo(torch.float32).min
        e = evidence.detach()[:, None].masked_fill(~masks, floor)
        w = e.softmax(-1).masked_fill(~masks, 0)
        mean = torch.bmm(w.to(h.dtype), h.detach()).float()
        alive = masks.any(-1)
        peak = e.amax(-1).masked_fill(~alive, 0)
        # Peak height and concentration convey absolute fit and ambiguity.
        summary = torch.cat((mean, peak[..., None], w.amax(-1, keepdim=True)), -1)
        odds = self.route(summary.flatten(1)).float()
        norm = scores[:, None].masked_fill(~masks, floor).logsumexp(-1)
        shift = (odds[:, :2] - norm).masked_fill(~alive, 0)
        return scores + torch.where(generated, shift[:, 1:], shift[:, :1]), odds[:, 2:]

    def forward(self, x, generated, valid, attend, reference=False, separate=False, residual=False):
        """x is [B,K,16], generated and valid are [B,K] masks. Scalar switches select arms."""
        # When the reference kernel is active, there is no second path that
        # could learn an adverse coefficient for match availability.
        u = x[..., 5:8]
        features = torch.cat((x[..., :5], u * (1.0 - reference * 1.0)), -1)
        h = self.evidence(features)
        match = u[..., :2].mean(-1).square() * (-torch.expm1(-u[..., 2]))
        ref = -F.softplus(self.log_strength) * torch.log1p(-match)
        # Masked logits stay fp32 even for large negative likelihood gaps.
        evidence = self.spectral(h).squeeze(-1).float() + x[..., 0] + ref * (reference | residual)
        ctx = self.context(torch.cat((h.detach(), x[..., 8:], generated[..., None].float()), dim=-1))
        local = evidence.detach() + self.local(ctx).squeeze(-1).float()
        # Condition four heads on each source. Empty routes give exactly zero messages.
        db = valid & ~generated
        gen = valid & generated
        masks = torch.stack((db, gen), dim=1)
        allowed = masks.repeat_interleave(4, dim=1)
        logits = self.select(ctx).transpose(1, 2).float() + local[:, None, :]
        weights = logits.masked_fill(~allowed, torch.finfo(torch.float32).min).softmax(-1)
        bank = torch.bmm(weights.masked_fill(~allowed, 0).to(ctx.dtype), ctx)
        state = self.read(bank.flatten(1))
        interaction = self.message(ctx * state[:, None, :]).squeeze(-1).float()
        scores = local + interaction * attend
        outside = self.outside(state).float()
        routed, route_outside = self._route(scores, evidence, h, masks, generated)
        if isinstance(separate, bool):
            separate = x.new_tensor(separate, dtype=torch.bool)
        scores = torch.where(separate, routed, scores)
        outside = torch.where(separate, route_outside, outside)
        return scores.masked_fill(~valid, -torch.inf), evidence.masked_fill(~valid, -torch.inf), outside


def objective(scores, evidence, outside, target, include_outside):
    """Target K means absent. Misses never become fake positive structures."""
    present = target != scores.size(1)
    physical = F.cross_entropy(
        evidence,
        torch.where(target == -100, scores.size(1), target),
        reduction="none",
        ignore_index=scores.size(1),
    )
    out_logit = torch.where(include_outside, outside, -torch.inf)
    joint = torch.cat((scores, out_logit), dim=1)
    supported = (present | include_outside) & (target != -100)
    loss = F.cross_entropy(joint, torch.where(supported, target, -100), reduction="none")
    hits = present & (target != -100)
    return physical.sum() / hits.sum().clamp_min(1) + loss.sum() / supported.sum().clamp_min(1)
