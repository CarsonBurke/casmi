"""Learn how two structures differ in one acquisition.

The leading dimension is independent scans. Only the objective receives
matched partners, acquisition identity, exclusive labels and intensity ratios.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Response(NamedTuple):
    margin: Tensor  # [scan], X minus Y
    direction: Tensor  # [scan, ion], conditional sign of detection
    intensity: Tensor  # [scan, ion], log relative intensity X minus Y
    contributions: Tensor


class IonExchange(nn.Module):
    """A set of peaks communicates separately in each graph's coordinates."""

    def __init__(self, width: int, heads: int = 4):
        super().__init__()
        if width % heads:
            raise ValueError("head width must divide the embedding")
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width, bias=False))
        self.project = nn.Linear(width, width, bias=False)
        self.update = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        batch, peaks, width = x.shape
        qkv = self.qkv(x).view(batch, peaks, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        residual = x + self.project(context.transpose(1, 2).reshape(batch, peaks, width))
        return residual + self.update(residual)


class ResponseReader(nn.Module):
    """An antisymmetric decision over oriented per-ion graph observations.

    evidence is [scans, peaks, 2, channels], query is [scans, peaks, 8].
    Mask padding before linear algebra. Pool only differences, including for
    the auxiliary intensity target, to prevent graph-independent predictions.
    """

    def __init__(self, channels: int, width: int = 64, layers: int = 2):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(2 * channels + 8, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.exchange = nn.ModuleList(IonExchange(width) for _ in range(layers))
        self.read = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4)
        )

    def forward(self, evidence: Tensor, query: Tensor, valid: Tensor) -> Response:
        b, p = valid.shape
        if evidence.shape[:3] != (b, p, 2) or query.shape != (b, p, 8) or valid.dtype != torch.bool:
            raise ValueError("Need two graphs per observed ion, eight scan features and a boolean mask")
        features = evidence.masked_fill(~valid[..., None, None], 0)
        q = query.masked_fill(~valid[..., None], 0)
        x = features.transpose(1, 2)
        # Under graph swap the two branches exchange places, including all context.
        z = torch.cat((x, x - x.flip(1), q[:, None].expand(-1, 2, -1, -1)), dim=-1)
        h = self.embed(z.flatten(0, 1))
        mask = valid[:, None, :].expand(-1, 2, -1).reshape(2 * b, 1, 1, p)
        for layer in self.exchange:
            h = layer(h, mask)
        raw = self.read(h).float().reshape(b, 2, p, 4)
        left, right = raw.masked_fill(~valid[:, None, :, None], 0).unbind(1)
        evidence_delta, direction, ratio, _ = (left - right).unbind(-1)
        confidence = torch.sigmoid((left[..., 3] + right[..., 3]) * 0.5)
        # A shared reliability gate can discount ambiguous or poorly matched ions.
        weight = confidence / valid.sum(-1, keepdim=True).float().clamp_min(1).sqrt()
        contributions = weight * evidence_delta
        return Response(contributions.sum(-1), direction, ratio, contributions)


def paired_loss(
    out: Response,
    valid: Tensor,
    presence: Tensor,
    ratio: Tensor,
    shared: Tensor,
    pair_weight: Tensor,
    *,
    intensity: bool = True,
) -> Tensor:
    """Return one loss per pair. Scans are interleaved s (from X), t (from Y).

    The ratio label uses the query's own intensity as numerator. Convert it to
    X minus Y *before* regression. Presence is already in X,Y orientation.
    """
    n, p = valid.shape
    if n != 2 * len(pair_weight) or any(t.shape != (n, p) for t in (presence, ratio, shared)):
        raise ValueError("Paired labels require aligned adjacent acquisitions")
    sign = 1.0 - 2.0 * (torch.arange(n, device=valid.device) % 2).float()
    positive = out.margin * sign

    def reduce_ions(cost: Tensor, mask: Tensor) -> Tensor:
        return cost.masked_fill(~mask, 0).sum(1) / mask.sum(1).clamp_min(1)

    single = F.softplus(-positive)
    assignment = F.softplus(-positive.reshape(-1, 2).mean(1))
    ion = F.softplus(torch.where(presence == 0, -out.direction, out.direction))
    single = single + 0.5 * reduce_ions(ion, (presence < 2) & valid)
    if intensity:
        residual = F.smooth_l1_loss(out.intensity, ratio * sign[:, None], reduction="none")
        single = single + 0.25 * reduce_ions(residual, shared & valid)
    return (single.reshape(-1, 2).mean(1) + 0.25 * assignment) * pair_weight
