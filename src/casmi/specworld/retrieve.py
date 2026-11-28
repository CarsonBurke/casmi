"""Exact peak-to-slot retrieval and wrong-spectrum supervision."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from casmi.specworld.contracts import MolState, SpecAnalogState


def score_slots(
    phi: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    *,
    chunk_size: int = 512,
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
        per_peak = evidence.float().logsumexp(dim=2)
        scored.append((per_peak * weights[:, None, :]).sum(-1))
    return torch.cat(scored, dim=1)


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
