"""Teach a single inverse which of two observed spectra supports a proposed join."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective, refit

ARMS = ("decoy", "transfer", "both")


def penalties(margins: Tensor, live: Tensor) -> tuple[Tensor, Tensor]:
    """Rows are observations, columns are true-minus-swapped structures.

    For a fixed column the same two molecules are scored twice. Differencing
    along the observation axis removes any spectrum-independent preference.
    Average the two directions so one exchange weighs one example.
    """
    own = margins.diagonal(dim1=1, dim2=2)
    cross = margins.flip(1).diagonal(dim1=1, dim2=2)
    direct = F.softplus(-own).mean(1)
    transfer = F.softplus((cross - own) * 0.5).mean(1)
    return (direct * live).sum(), (transfer * live).sum()


def exchange(q0, q1, c0, c1, alternative0, alternative1, live):
    """Evaluate all four margins without constructing an all-by-all score matrix."""
    queries = torch.stack((q0, q1), 1)
    differences = torch.stack((c0 - alternative0, c1 - alternative1), 1)
    with torch.autocast(queries.device.type, enabled=False):
        margins = torch.bmm(queries.float(), differences.float().transpose(1, 2))
    return penalties(margins, live)


def objective(
    model: isomer.Isomer,
    indices: Tensor,
    weights: Tensor,
    bits: Tensor,
    composition: Tensor,
    live: Tensor,
    negative: Tensor,
    negative_group: Tensor,
    log_weight: Tensor,
    *,
    anchor: Tensor,
    partner: tuple[Tensor, Tensor],
    partner_bits: Tensor,
    swapped: Tensor,
    active: Tensor,
    arm: str,
    kernel: str = "dense",
) -> Tensor:
    """Share the original owner encodings between ranking and fragment exchange."""
    if arm not in ARMS:
        raise ValueError("unknown exchange objective")
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(dim=1)
    bce = (per_owner * live).sum()
    candidate = model.candidate(bits)
    scores = (query @ candidate.T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    expanded = isomer._expanded(scores, other, composition, live, negative_group, log_weight)
    paired = pair_objective.paired_loss(scores, composition, live)
    loss = 64 * bce + retrieval.sum() + expanded.sum() + paired.sum()

    partner_query, _ = model.spectrum(*partner, kernel=kernel)
    partner_cand, swapped0, swapped1 = model.candidate(torch.cat((partner_bits, swapped))).chunk(3)
    direct, transfer = exchange(
        query[anchor], partner_query, candidate[anchor], partner_cand, swapped0, swapped1, active
    )
    if arm in ("decoy", "both"):
        loss = loss + direct
    if arm in ("transfer", "both"):
        loss = loss + transfer
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), expanded.sum(), direct, transfer))
