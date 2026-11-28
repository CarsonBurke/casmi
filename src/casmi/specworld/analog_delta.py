"""Candidate-conditioned transport of measured library peaks.

The query supplies only the observed peak response. Retrieval, edit projection,
and the predicted transport stay fixed across right and swapped observations.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

SIGMA_DA = .016
WINDOW_DA = .045


class AnalogGeometry(NamedTuple):
    # Leading axes are query, candidate, neighbour.
    donor_peaks: torch.Tensor  # (..., peak, 2): measured m/z and normalized intensity
    edit: torch.Tensor  # (..., peak, feature): donor-local atom and bond changes
    centres: torch.Tensor  # (..., peak, hypothesis): unshifted and projected m/z
    allowed: torch.Tensor  # (..., peak, hypothesis): valid hypotheses
    births: torch.Tensor  # (..., birth, 2): candidate fragment m/z and edit support
    condition: torch.Tensor  # (..., feature): mapped fraction and acquisition difference
    coverage: torch.Tensor  # (...): near-neighbour coverage in [0, 1], zero for padding


class PeakView(NamedTuple):
    mz: torch.Tensor  # (query, peak), sorted with +inf for padding
    intensity: torch.Tensor  # (query, peak), normalized and zero for padding


class Transport(NamedTuple):
    centres: torch.Tensor  # (query, candidate, neighbour, hypothesis)
    weight: torch.Tensor
    attention: torch.Tensor  # (query, candidate, neighbour)
    coverage: torch.Tensor  # (query, candidate)


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = logits.float().masked_fill(~mask, torch.finfo(torch.float32).min)
    return values.softmax(-1).masked_fill(~mask, 0.)


def peak_response(view: PeakView, centres: torch.Tensor) -> torch.Tensor:
    """Resolve nearby mass matches without materializing candidate × query-peak pairs."""
    # The transport stores a finite placeholder for every masked hypothesis.
    query_mz, intensity = view
    targets = centres.float().flatten(1).contiguous()
    after = torch.searchsorted(query_mz, targets, out_int32=True)
    left = (after - 1).clamp_min(0).long()
    right = after.clamp_max(query_mz.size(1) - 1).long()
    dl = (query_mz.gather(1, left) - targets).abs()
    dr = (query_mz.gather(1, right) - targets).abs()
    wl = intensity.gather(1, left) * torch.exp(-.5 * (dl / SIGMA_DA).square())
    wr = intensity.gather(1, right) * torch.exp(-.5 * (dr / SIGMA_DA).square())
    wl = wl.masked_fill(dl > WINDOW_DA, 0.)
    wr = wr.masked_fill(dr > WINDOW_DA, 0.)
    return torch.maximum(wl, wr).view_as(centres)


class AnalogDeltaReader(nn.Module):
    """Predict survival, movement and appearance from a measured donor and its edit."""

    def __init__(self, edit_channels: int, condition_channels: int, width: int = 64):
        super().__init__()
        self.peak = nn.Sequential(nn.Linear(2 + edit_channels + condition_channels, width), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(width, width), nn.SiLU())
        self.move_context = nn.Linear(width, width)
        self.move_shift = nn.Linear(1, width, bias=False)
        self.move = nn.Linear(width, 1)
        self.vanish = nn.Linear(width, 1)
        self.appear = nn.Sequential(nn.Linear(width + 2, width), nn.SiLU(), nn.Linear(width, 1))
        self.attention = nn.Linear(width, 1)
        self.scale = nn.Parameter(torch.tensor(4.))

    def predict_lanes(self, geometry: AnalogGeometry):
        peaks, edit, centres, allowed, births, condition, coverage = geometry
        mz, intensity = peaks.unbind(-1)
        live_donor = coverage > 0.
        peak_valid = (intensity > 0.) & live_donor.unsqueeze(-1)
        mz = mz.masked_fill(~peak_valid, 0.)
        intensity = intensity.masked_fill(~peak_valid, 0.)
        edit = edit.masked_fill(~peak_valid.unsqueeze(-1), 0.)
        condition = condition.masked_fill(~live_donor.unsqueeze(-1), 0.)
        allowed = allowed & peak_valid.unsqueeze(-1)
        centres = centres.masked_fill(~allowed, 0.)
        local = torch.cat(
            (torch.stack((mz / 1000., intensity.sqrt()), dim=-1),
             edit, condition.unsqueeze(-2).expand(*edit.shape[:-1], condition.size(-1))), dim=-1,
        )
        h = self.peak(local)
        intensity = intensity.float()
        intensity = intensity / intensity.sum(-1, keepdim=True).clamp_min(1e-8)
        summary = self.context((h * intensity.unsqueeze(-1)).sum(-2))
        h = h + summary.unsqueeze(-2)
        shifts = (centres - mz.unsqueeze(-1)) / 100.
        moved = self.move(F.silu(
            self.move_context(h).unsqueeze(-2) + self.move_shift(shifts.unsqueeze(-1))
        )).squeeze(-1)
        # The last state is disappearance, a sink with no query peak.
        transitions = torch.cat((moved.float().masked_fill(~allowed, torch.finfo(torch.float32).min),
                                 self.vanish(h).float()), dim=-1).softmax(-1)[..., :-1]
        moved_mass = (transitions * intensity.unsqueeze(-1)).flatten(-2)

        # The donor's removed ion current can be reassigned to candidate fragments.
        # An extra sink allows the model to decline every appearance hypothesis.
        birth_valid = (births[..., 1] > 0.) & live_donor.unsqueeze(-1)
        births = births.masked_fill(~birth_valid.unsqueeze(-1), 0.)
        birth_features = torch.stack((births[..., 0] / 1000., births[..., 1]), dim=-1)
        birth_context = summary.unsqueeze(-2).expand(*births.shape[:-1], summary.size(-1))
        birth_logits = self.appear(torch.cat((birth_context, birth_features), dim=-1)).squeeze(-1).float()
        birth_logits = birth_logits.masked_fill(~birth_valid, torch.finfo(torch.float32).min)
        allocation = F.pad(birth_logits, (0, 1)).softmax(-1)[..., :-1]
        removed = (intensity.sum(-1, keepdim=True) - moved_mass.sum(-1, keepdim=True)).clamp_min(0.)
        weight = torch.cat((moved_mass, allocation * removed), dim=-1)
        masses = torch.cat((centres.masked_fill(~allowed, 0.).flatten(-2),
                            births[..., 0].masked_fill(~birth_valid, 0.)), dim=-1)
        live = live_donor & peak_valid.any(-1)
        return masses, weight, self.attention(summary).squeeze(-1), live

    def neighbour_attention(self, logits, live, coverage):
        # Attenuate evidence without renormalizing away the lack of close donors.
        return _masked_softmax(logits, live) * coverage

    def predict(self, geometry: AnalogGeometry) -> Transport:
        masses, weight, logits, live = self.predict_lanes(geometry)
        attention = self.neighbour_attention(logits, live, geometry.coverage)
        return Transport(masses, weight, attention, attention.sum(-1))

    def evidence_from_lanes(self, attention, per_donor):
        return self.scale.exp() * (attention * per_donor).sum(-1)

    def evidence(self, transport: Transport, response: torch.Tensor) -> torch.Tensor:
        per_donor = (transport.weight * response).sum(-1)
        return self.evidence_from_lanes(transport.attention, per_donor)

    def forward(
        self, geometry: AnalogGeometry, observed: PeakView, references: tuple[PeakView, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Center on independent matched scans, shared by right and permuted scoring.

        The reference views have the same condition law and must contain neither
        observation nor its copy component. Keeping them fixed is essential.
        """
        if not references:
            raise ValueError("an independent null reference is required")
        transport = self.predict(geometry)
        control = sum(peak_response(view, transport.centres) for view in references) / len(references)
        contrast = peak_response(observed, transport.centres) - control
        return self.evidence(transport, contrast), transport.coverage


def exact_key_loss(
    scores: torch.Tensor, same_key: torch.Tensor, eligible: torch.Tensor,
) -> torch.Tensor:
    """Listwise NLL on bags packed with one representative per exact key."""
    present = eligible.any(-1)
    truth = same_key & eligible
    torch._assert_async((truth.sum(-1) == present).all(), "each nonempty bag requires one exact truth key")
    logits = scores.float().masked_fill(~eligible, torch.finfo(torch.float32).min)
    loss = logits.logsumexp(-1) - scores.float().masked_fill(~truth, 0.).sum(-1)
    return loss.masked_fill(~present, 0.).sum() / present.sum().clamp_min(1)


def calibrated_confidence(
    scores: torch.Tensor, eligible: torch.Tensor, inverse_temperature: torch.Tensor,
) -> torch.Tensor:
    """Convert one logit per exact key to probabilities using a reserve-fit temperature."""
    return _masked_softmax(scores * inverse_temperature, eligible)
