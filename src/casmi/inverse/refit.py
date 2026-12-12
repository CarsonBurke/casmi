"""From measured mass and loss channels to a searchable structure embedding.

The public score is the dot product of two independently encoded vectors.
Only fitting uses molecular formulas. Neither encoder receives IDs, roles,
the other encoder's inputs or any other entries in the candidate bank.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ARMS = ("bits", "joint")
WIDTH = 65536
BITS = 9216
HIDDEN = 256


def unpack(packed: Tensor, shifts: Tensor) -> Tensor:
    """The physical pack stores each group of eight bits most significant first."""
    return ((packed[..., None] >> shifts) & 1).flatten(-2)


class Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class Inverse(nn.Module):
    """Predict fingerprint log odds relative to the fitting prior.

    Observations are padded sparse vectors. Indices in each row are unique
    apart from the trailing zero-weight padding at index `width`. The two
    kernels evaluate the same linear input map. Dense scatter writes padding
    to an unused aligned column so it cannot overwrite the real zero bin.
    """

    def __init__(self, arm: str, *, width: int = WIDTH, bits: int = BITS, hidden: int = HIDDEN):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown inverse model {arm!r}")
        self.arm = arm
        self.mass = nn.Parameter(torch.empty(width, hidden).normal_(std=0.04))
        self.encoder = nn.Sequential(
            nn.LayerNorm(hidden), Residual(hidden), Residual(hidden), nn.LayerNorm(hidden)
        )
        self.log_odds = nn.Linear(hidden, bits, bias=False)
        self.register_buffer("prior", torch.zeros(bits))
        if arm == "joint":
            self.query = nn.Linear(hidden, hidden)
            self.structure = nn.Sequential(
                nn.Linear(bits, hidden), nn.LayerNorm(hidden), Residual(hidden), nn.LayerNorm(hidden)
            )

    def project(self, indices: Tensor, weights: Tensor, *, kernel: str = "dense") -> Tensor:
        width = self.mass.shape[0]
        if kernel == "dense":
            x = weights.new_zeros((len(weights), width + 16))
            x.scatter_(1, indices, weights)
            return x[:, :width] @ self.mass
        if kernel == "bag":
            # Remap the zero-weight pad to a valid address. It contributes
            # neither a value nor a gradient to the first mass channel.
            return F.embedding_bag(
                indices.masked_fill(indices == width, 0),
                self.mass.to(weights.dtype),
                per_sample_weights=weights,
                mode="sum",
            )
        raise ValueError(f"unknown projection {kernel!r}")

    def spectrum(self, indices: Tensor, weights: Tensor, *, kernel: str = "dense") -> tuple[Tensor, Tensor]:
        signal = self.project(indices, F.dropout(weights, 0.12, self.training), kernel=kernel)
        hidden = self.encoder(signal)
        evidence = self.log_odds(hidden)
        query = 40 * F.normalize(evidence.float())
        if self.arm == "joint":
            query = torch.cat((query, 24 * F.normalize(self.query(hidden).float())), dim=-1)
        return query, evidence.float() + self.prior

    def candidate(self, bits: Tensor) -> Tensor:
        code = F.normalize(bits.float())
        if self.arm == "joint":
            code = torch.cat((code, F.normalize(self.structure(bits).float())), dim=-1)
        return code

    def forward(self, indices: Tensor, weights: Tensor, bits: Tensor) -> Tensor:
        """All query × candidate scores. Neither axis has to match the other."""
        query, _ = self.spectrum(indices, weights)
        return query @ self.candidate(bits).T


def ranking_loss(scores: Tensor, composition: Tensor, live: Tensor) -> tuple[Tensor, Tensor]:
    """Return per-owner retrieval losses, excluding padded rows from both directions.

    Every live diagonal entry is a distinct key. For singletons the conditional
    log likelihood is exactly zero. A tail pad repeats the first real owner.
    """
    positive = scores.diagonal()
    all_rows = scores.masked_fill(~live[None], -torch.inf).logsumexp(1)
    all_cols = scores.masked_fill(~live[:, None], -torch.inf).logsumexp(0)
    same = composition[:, None] == composition[None, :]
    conditional = scores.masked_fill(~(same & live[None]), -torch.inf).logsumexp(1)
    return (0.5 * (all_rows + all_cols) - positive) * live, (conditional - positive) * live


def objective(
    model: Inverse,
    indices: Tensor,
    weights: Tensor,
    bits: Tensor,
    composition: Tensor,
    live: Tensor,
    *,
    kernel: str,
) -> Tensor:
    """Total losses per batch. Normalize once by mean batch size in the trainer."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1)
    bce = (per_owner * live).sum()
    if model.arm == "bits":
        return torch.stack((64 * bce, bce))
    scores = (query @ model.candidate(bits).T).float()
    retrieval, conditional = ranking_loss(scores, composition, live)
    joint = 64 * bce + retrieval.sum() + conditional.sum()
    return torch.stack((joint, bce, retrieval.sum(), conditional.sum()))
