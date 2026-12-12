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


def _cell_shift(
    relative: torch.Tensor, local: torch.Tensor, valid: torch.Tensor, cell: torch.Tensor
) -> torch.Tensor:
    """Per-key log Z(physical) minus log Z(physical + local), inside one source and formula."""
    # Use two lanes for a shared stable segmented logsumexp. The centering
    # constant is immaterial to the derivative and absent groups are inert.
    values = torch.stack((relative, relative + local), -1)
    index = cell[..., None].expand_as(values)
    masked = values.masked_fill(~valid[..., None], -torch.inf)
    centers = torch.full_like(masked, -torch.inf)
    centers.scatter_reduce_(1, index, masked.detach(), reduce="amax")
    centers.masked_fill_(~centers.isfinite(), 0)
    weights = (masked - centers.gather(1, index)).exp()
    totals = torch.zeros_like(weights).scatter_add_(1, index, weights)
    partition = centers + totals.clamp_min(1).log()
    return (partition[..., 0] - partition[..., 1]).gather(1, cell)


class CalibratedSource(nn.Module):
    """Separate source probability from conditional comparisons within each formula.

    Given detached physical logits e, source s and formula f:

      log odds(generated) = intercept + scale * (max e_generated - max e_catalogue)
      P(f | s) = sum of softmax(e_s) on f
      P(key | s, f) = softmax(e + local) within (s, f)

    The calibration never reads route or popularity features. Its slope is
    positive and starts at one. Direct reference observations, physical
    confidence and acquisition summaries may calibrate the source decision.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calibration = nn.Linear(10, 2)
        nn.init.zeros_(self.calibration.weight)
        nn.init.zeros_(self.calibration.bias)

    def forward(
        self,
        physical: torch.Tensor,
        local: torch.Tensor,
        context: torch.Tensor,
        bag: torch.Tensor,
        valid: torch.Tensor,
        cell: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(physical.device.type, enabled=False):
            e = physical.detach().float().masked_fill(~valid, 0.0)
            generated = context[..., 0] > 0.5
            masks = torch.stack((valid & ~generated, valid & generated), dim=1)
            present = masks.any(-1)
            peak = e[:, None].masked_fill(~masks, -torch.inf).amax(-1).masked_fill(~present, 0.0)
            relative = e - _by_key(peak, generated)
            normalizer = _partition(relative, masks, present)
            posterior = (relative - _by_key(normalizer, generated)).masked_fill(~valid, -torch.inf).exp()
            deficit = (masks * (-posterior * relative)[:, None]).sum(-1).asinh()
            matches = context[..., 12:15].masked_fill(~masks[:, 0, :, None], 0.0)
            reference = (posterior[..., None] * matches).sum(1)
            inputs = torch.cat((bag[:, 0].detach(), deficit, reference), dim=-1)
            offset, raw_scale = self.calibration(inputs).unbind(-1)
            scale = nn.functional.softplus(raw_scale + 0.541324854612918)  # inverse softplus(1)
            change = offset + (scale - 1.0) * (peak[:, 1] - peak[:, 0])
            change = change.masked_fill(~present.all(-1), 0.0)
            # Symmetric shifts preserve the physical peak gauge at initialization.
            mass_shift = torch.stack((-0.5 * change, 0.5 * change), dim=1) - normalizer
            local = local + _cell_shift(relative, local, valid, cell)
            return (local + _by_key(mass_shift, generated)).masked_fill(~valid, 0.0)
