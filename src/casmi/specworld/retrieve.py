"""Exact peak-to-slot retrieval and wrong-spectrum supervision."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from casmi.specworld.contracts import MolState, SpecAnalogState


def score_slots(
    phi: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    *,
    chunk_size: int = 512,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score all candidate slots with bounded (B, chunk_size, slots, peaks) workspace.

    Peak weights are normalized once per query by the caller. The slot reduction
    uses float32 log-sum-exp. With gradients enabled, autograd saves each
    chunk for backward. The chunk bound applies to inference workspace.
    """
    if phi.ndim != 3 or weights.shape != phi.shape[:2] or slots.ndim != 4:
        raise ValueError("expected query (B,P,D), weights (B,P), and molecule slots (B,K,S,D)")
    if slots.size(0) != phi.size(0) or slots.size(-1) != phi.size(-1) or slots.size(-2) < 1:
        raise ValueError("mismatched batch or slot dimensions")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not slots.size(1):
        return phi.new_empty((phi.size(0), 0), dtype=torch.float32)
    q = phi.transpose(1, 2)
    scored = []
    for block in slots.split(chunk_size, dim=1):
        evidence = torch.bmm(block.flatten(1, 2).to(q.dtype), q).unflatten(1, (block.size(1), block.size(2)))
        evidence = evidence.float()
        if scale is not None:
            evidence = evidence * scale
        per_peak = evidence.logsumexp(dim=2)
        scored.append((per_peak * weights[:, None, :]).sum(-1))
    return torch.cat(scored, dim=1)


class CosineSlots(nn.Module):
    """Length-invariant slot readout with a learned logit scale of at least two."""

    def __init__(self, initial_scale: float = 16.0):
        super().__init__()
        if not math.isfinite(initial_scale) or initial_scale <= 2:
            raise ValueError("the initial cosine scale must be finite and greater than two")
        # Inverse softplus keeps the floor differentiable during training.
        extra = initial_scale - 2
        self.raw_scale = nn.Parameter(torch.tensor(extra + math.log(-math.expm1(-extra))))

    def scale(self) -> torch.Tensor:
        return 2 + F.softplus(self.raw_scale.float())

    @staticmethod
    def unit(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=-1, eps=1e-6).to(x.dtype)


class CenteredSlotReadout(CosineSlots):
    """Route peaks to slot channels before subtracting a fit-only query reference.

    The final score is bilinear in the routed query and cached molecule. A zero-mean
    routed query therefore gives zero reference-mean score for every molecule.
    """

    def __init__(self, d_slot: int, k_slots: int):
        super().__init__()
        self.route = nn.Linear(d_slot, k_slots, bias=False)
        self.register_buffer("reference", torch.zeros(k_slots * d_slot))

    def query_features(self, phi: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        unit = self.unit(phi)
        route = self.route(unit) * math.sqrt(phi.size(-1))
        mass = route.float().softmax(-1) * weights[..., None]
        routed = torch.bmm(mass.transpose(1, 2).to(unit.dtype), unit)
        return self.unit(routed.flatten(1).float())

    def center(self, features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return (features - self.reference).masked_fill(~weights.any(-1, keepdim=True), 0)

    def molecules(self, slots: torch.Tensor) -> torch.Tensor:
        return self.unit(slots) / math.sqrt(slots.size(-2))

    @staticmethod
    def score(query: torch.Tensor, slots: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.bmm(slots.flatten(-2).to(query.dtype), query.unsqueeze(-1)).squeeze(-1).float() * scale


def masked_score_variance(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Float32 population variance on the active columns of each query."""
    x = scores.float()
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    mean = x.masked_fill(~valid, 0).sum(-1, keepdim=True) / count
    centered = (x - mean).masked_fill(~valid, 0)
    return (centered.square().sum(-1, keepdim=True) / count).squeeze(-1)


def relative_null_penalty(right, wrong, safe):
    """Suppress null-score spread relative to a detached right-view reference."""
    if right.shape != wrong.shape or right.shape != safe.shape:
        raise ValueError("right scores, null scores and mask must align")
    real_var = masked_score_variance(right.detach(), safe)
    null_var = masked_score_variance(wrong, safe)
    active = safe.sum(-1) >= 2
    row = torch.log1p(null_var / real_var.clamp_min(.25))
    penalty = torch.where(active, row, 0).sum() / active.sum().clamp_min(1)
    return penalty, real_var, null_var


def null_covariance_penalty(right, wrong, safe):
    """Squared masked Pearson correlation with only the right view detached.

    Differentiating the null norm prevents reduction of the null amplitude alone
    from lowering the penalty, apart from the numerical epsilon at zero spread.
    """
    if right.shape != wrong.shape or right.shape != safe.shape:
        raise ValueError("right scores, null scores and mask must align")
    count = safe.sum(-1, keepdim=True).clamp_min(1)

    def center(x):
        x = x.float()
        mean = x.masked_fill(~safe, 0).sum(-1, keepdim=True) / count
        return (x - mean).masked_fill(~safe, 0)

    r, w = center(right.detach()), center(wrong)
    rnorm2, wnorm2 = r.square().sum(-1), w.square().sum(-1)
    dot = (r * w).sum(-1)
    corr2 = dot.square() / (rnorm2.clamp_min(1e-12) * wnorm2.clamp_min(1e-12))
    active = safe.sum(-1) >= 2
    penalty = torch.where(active, corr2, 0).sum() / active.sum().clamp_min(1)
    return penalty, rnorm2 / count[:, 0], wnorm2.detach() / count[:, 0]


def peak_weights(spec: SpecAnalogState) -> torch.Tensor:
    """Normalize valid peak weights and return zeros for an empty acquisition."""
    weights = spec.peak_intensity.float().masked_fill(~spec.peak_valid, 0)
    total = weights.sum(-1, keepdim=True)
    return weights / torch.where(total > 0, total, 1)


def retrieve(molecules: MolState, spec: SpecAnalogState, *, chunk_size: int = 512) -> torch.Tensor:
    """Return retrieval logits aligned to the candidate bag, with padding at -inf."""
    phi = spec.phi_query.masked_fill(~spec.peak_valid[..., None], 0)
    logits = score_slots(phi, peak_weights(spec), molecules.psi_slots, chunk_size=chunk_size)
    return logits.masked_fill(~molecules.cand_valid, -torch.inf)


def retrieval_loss(
    scores: torch.Tensor,
    truth_idx: torch.Tensor,
    wrong_scores: torch.Tensor,
    wrong_valid: torch.Tensor,
    *,
    perm_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Listwise CE plus a uniform cross-entropy on signed wrong-spectrum roles.

    Wrong cells containing an equivalent donor truth must be excluded by the
    caller. Unmatched rows (fewer than two safe rivals) contribute zero.
    """
    if scores.shape != wrong_scores.shape or scores.shape != wrong_valid.shape or truth_idx.shape != scores.shape[:1]:
        raise ValueError("retrieval scores, wrong-spectrum mask and truth indices must align")
    rank = F.cross_entropy(scores.float(), truth_idx)
    count = wrong_valid.sum(-1)
    safe_count = count.clamp_min(1)
    wrong = wrong_scores.float().masked_fill(~wrong_valid, 0)
    mean = wrong.sum(-1) / safe_count
    centered = (wrong - mean[:, None]).masked_fill(~wrong_valid, -torch.inf)
    centered = torch.where(count[:, None] > 0, centered, 0)
    uniform_kl = centered.logsumexp(-1) - safe_count.float().log()
    active = count >= 2
    anti = torch.where(active, uniform_kl, 0).sum() / active.sum().clamp_min(1)
    return rank + perm_weight * anti, rank, anti
