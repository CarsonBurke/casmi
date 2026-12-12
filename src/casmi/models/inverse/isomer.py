"""Energy over structures in a measured spectrum's candidate inventory.

The catalogue arm retains the earlier dot-product representation exactly.
In the contrast arm the bit coordinates are unnormalized on the structure
side. Every shared bit cancels in a log odds comparison, regardless of the
two structures' other bits. The query chooses the precision of each channel.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import refit

ARMS = ("catalogue", "contrast")
CHANNELS = (2048, 4096, 2048, 1024)
HEADS = 8


class Isomer(refit.Inverse):
    def __init__(
        self,
        arm: str,
        *,
        width: int = refit.WIDTH,
        hidden: int = refit.HIDDEN,
        channels: tuple[int, ...] = CHANNELS,
        heads: int = HEADS,
    ):
        if arm not in ARMS or heads < 1 or hidden % heads or not channels or min(channels) <= 0:
            raise ValueError("invalid isomer encoder")
        super().__init__("joint", width=width, hidden=hidden, bits=sum(channels))
        self.policy = arm
        self.channels = channels
        self.heads = heads
        if self.policy == "contrast":
            # Start both channel budgets uniform. Preserve the previous
            # temperatures so the control and treatment have comparable scale.
            self.precision = nn.Linear(hidden, len(channels) + heads)
            nn.init.zeros_(self.precision.weight)
            nn.init.zeros_(self.precision.bias)

    def spectrum(self, indices: Tensor, weights: Tensor, *, kernel: str = "dense") -> tuple[Tensor, Tensor]:
        if self.policy == "catalogue":
            return super().spectrum(indices, weights, kernel=kernel)
        signal = self.project(indices, F.dropout(weights, 0.12, self.training), kernel=kernel)
        hidden = self.encoder(signal)
        odds = self.log_odds(hidden).float()
        channel, head = self.precision(hidden).float().split((len(self.channels), self.heads), dim=1)
        # Normalize by a fixed fit-population bit count, never by the drawing
        # whose score is being computed. The training prior is copied at load.
        scale = 40 * channel.softmax(dim=1)
        expected = self.prior.sigmoid().split(self.channels)
        blocks = [
            F.normalize(part, dim=1) * (scale[:, i : i + 1] * mass.sum().clamp_min(1.0e-8).rsqrt())
            for i, (part, mass) in enumerate(zip(odds.split(self.channels, dim=1), expected, strict=True))
        ]
        residue = F.normalize(self.query(hidden).float().unflatten(-1, (self.heads, -1)), dim=-1)
        blocks.append((residue * (24 * head.softmax(dim=1)).unsqueeze(-1)).flatten(1))
        return torch.cat(blocks, dim=1), odds + self.prior

    def _structure_parts(self, bits: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.structure(bits).float()
        if self.policy == "catalogue":
            return F.normalize(bits.float()), F.normalize(hidden)
        embedding = F.normalize(hidden.unflatten(-1, (self.heads, -1)), dim=-1).flatten(1)
        return bits, embedding.to(bits.dtype)

    def candidate(self, bits: Tensor) -> Tensor:
        return torch.cat(self._structure_parts(bits), dim=1)

    def negative_scores(self, query: Tensor, bits: Tensor) -> Tensor:
        if bits.requires_grad:
            return query @ self.candidate(bits).T
        fixed, learned = self._structure_parts(bits)
        device = query.device.type
        # Keep the same single contraction and matmul precision as candidate().
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else query.dtype
        return _FrozenBitsScore.apply(query.to(dtype), fixed.to(dtype), learned.to(dtype))


class _FrozenBitsScore(torch.autograd.Function):
    """Do not materialize the 9,216 unused input derivatives per negative.

    A single forward product preserves the accumulation order. The gradient
    through the structure tower needs only the last 256 columns of dCandidate.
    """

    @staticmethod
    def forward(ctx, query, fixed, learned):
        candidates = torch.cat((fixed, learned), dim=1)
        ctx.save_for_backward(query, candidates)
        ctx.width = fixed.shape[1]
        return query @ candidates.T

    @staticmethod
    def backward(ctx, grad):
        query, candidates = ctx.saved_tensors
        return grad @ candidates, None, grad.T @ query[:, ctx.width :]


def _expanded(scores, other, composition, live, negative_group, log_weight):
    """Sampled softmax with exact in-batch alternatives and sampled catalogue mass.

    An alternative in another group has no effect on a query. The batch
    denominator contains the target, even when the catalogue draw is empty.
    Never differentiate a logsumexp of an all-masked row.
    """
    member = (composition[:, None] == composition[None, :]) & live[None, :]
    # Padding repeats a real positive in the standard loader. Also keep a
    # finite diagonal for arbitrary inactive rows with unseen composition.
    member.fill_diagonal_(True)
    support = (composition[:, None] == negative_group[None, :]) & (negative_group[None, :] >= 0)
    within = scores.masked_fill(~member, -torch.inf)
    sampled = (other + log_weight[None, :]).masked_fill(~support, -torch.inf)
    log_z = torch.cat((within, sampled), dim=1).logsumexp(dim=1)
    return (log_z - scores.diagonal()) * live


def objective(
    model: Isomer,
    indices: Tensor,
    weights: Tensor,
    bits: Tensor,
    composition: Tensor,
    live: Tensor,
    negative: Tensor,
    negative_group: Tensor,
    log_weight: Tensor,
    *,
    kernel: str = "dense",
) -> Tensor:
    """Train directly on structures while preserving the full auxiliary targets."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(dim=1)
    bce = (per_owner * live).sum()
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    # The original diagnostics assume pads repeat a fitting composition.
    # Also support padding with a distinct sentinel and no in-group rivals.
    conditional = conditional.masked_fill(~live, 0.0)
    expanded = _expanded(scores, other, composition, live, negative_group, log_weight)
    loss = 64 * bce + retrieval.sum() + expanded.sum()
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), expanded.sum()))
