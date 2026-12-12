"""Catalogue and generated probability conditional on an answer in the slate."""

from __future__ import annotations

import torch
from torch import nn


def _by_key(x: torch.Tensor, generated: torch.Tensor) -> torch.Tensor:
    return torch.where(generated, x[:, 1:], x[:, :1])


def _partition(logits: torch.Tensor, masks: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    # An empty logsumexp of -inf has undefined derivatives, even behind a later mask.
    rows = logits[:, None].masked_fill(~masks, torch.finfo(logits.dtype).min)
    return rows.logsumexp(-1).masked_fill(~present, 0.0)


class SourceOdds(nn.Module):
    """Use spectral weights to price a learned observation within each source.

    Write e for detached physical scores, u for the learned proposal and
    reference evidence, d for the existing context residual. For source s,

        log mass(s) = max(e_s) + log E[exp(u) | softmax(e_s)]
        log P(k | s) = log_softmax(e_s + u_s + d_s)[k]

    The final softmax normalizes the two masses. Uniformly replicating one
    source leaves its mass unchanged at fixed evidence. Popularity may order
    catalogue keys through d without affecting either mass. Missing sources
    have no valid keys. The outside event is trained separately.
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        # Two spectral gaps, generated flag, three direct C1 observations,
        # five proposal observations, four unexplained-peak stats and survival.
        self.support = nn.Sequential(nn.Linear(16, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.support[-1].weight)
        nn.init.zeros_(self.support[-1].bias)

    def forward(
        self,
        physical: torch.Tensor,
        local: torch.Tensor,
        context: torch.Tensor,
        bag: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return the additive Stream B correction in the physical score gauge."""
        with torch.autocast(physical.device.type, enabled=False):
            e = physical.detach().float().masked_fill(~valid, 0.0)
            generated = context[..., 0] > 0.5
            masks = torch.stack((valid & ~generated, valid & generated), dim=1)
            present = masks.any(-1)
            raw = e[:, None].masked_fill(~masks, torch.finfo(e.dtype).min)
            peak = raw.amax(-1)
            best = peak.amax(-1, keepdim=True).masked_fill(~present.any(-1, keepdim=True), 0.0)
            relative = e - _by_key(peak.masked_fill(~present, 0.0), generated)
            gaps = torch.stack((relative, e - best), dim=-1).asinh()
            # No context normalization or pooling may mix in the catalogue
            # priors (1:12), reference-library counts or precursor prior.
            proposals = context[..., 18:23].masked_fill(~generated[..., None], 0.0)
            features = torch.cat(
                (gaps, generated[..., None].float(), context[..., 12:15], proposals, bag.detach()), dim=-1
            )
            u = self.support(features).squeeze(-1)
            supported = relative + u
            update = _partition(supported, masks, present) - _partition(relative, masks, present)
            normalizer = _partition(supported + local, masks, present)
            delta = local + u + _by_key(update - normalizer, generated)
            return delta.masked_fill(~valid, 0.0)
