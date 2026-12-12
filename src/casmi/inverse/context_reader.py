"""Directed chemical context and reference evidence for the same event likelihood.

The root codes are shared across molecules. Reference terms are monotone in
physical support because a split excluding the true family must never teach
the model to penalize an exact spectrum. Neither head sees outcome metadata.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import cleavage
from casmi.inverse.cleavage_pack import Batch

ARMS = ("root", "donor", "context", "conditional")
DIMENSION = 8
CHANNELS = 21


def endpoints(batch: Batch, index: Tensor, codes: Tensor) -> Tensor:
    """Look up each orientation in the source drawing, never by relative rank."""
    molecule = index.flatten()[batch.candidate]
    ends = batch.cut[:, :2].int()
    flat = codes.view(-1, 2)
    return flat[molecule[:, None] * codes.size(1) + ends].int()


class Neighborhood(nn.Module):
    """Inject bond-aware rooted chemical states into the directed rate and mark."""

    def __init__(self):
        super().__init__()
        self.codebook = nn.Parameter(torch.zeros(10240, DIMENSION))
        self.project = nn.Linear(2 * DIMENSION, 32, bias=False)

    def forward(self, sides: Tensor, codes: Tensor) -> Tensor:
        # A dictionary of additive displacements starts at the measured
        # features, including for unseen contexts. Mask pad on lookup.
        hidden = self.codebook[codes] * (codes != 0)[..., None]
        delta = self.project(hidden.flatten(2))
        return sides + torch.tanh(delta * 4)


class Conservation(nn.Module):
    """Monotone diminishing returns for repeated evidence on a shared donor set."""

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.full((CHANNELS, 3), -2.4))

    def forward(self, support: Tensor) -> Tensor:
        # A bank of saturating response curves allows separate slopes
        # near zero and in the interior. Every contribution is nonnegative.
        slope, middle, low = F.softplus(self.raw.float() * 1.5).unbind(1)
        x = support.float()
        terms = x * slope + x / (0.25 + x) * middle + x / (0.025 + x) * low
        return terms.sum(-1)


class Reader(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown reader")
        self.physical = cleavage.Reader(paired=True)
        self.neighborhood = Neighborhood() if arm != "donor" else None
        self.conservation = Conservation() if arm != "root" else None

    def components(self, inputs, codes: Tensor, support: Tensor, *, retain=True) -> tuple[Tensor, Tensor]:
        batch, sides, *rest = inputs
        if retain and self.neighborhood is not None:
            sides = self.neighborhood(sides, codes)
        physical = self.physical(batch, sides, *rest)
        if self.conservation is None:
            return physical, torch.zeros_like(physical)
        return physical, self.conservation(support)

    def forward(self, inputs, codes, support):
        physical, conservation = self.components(inputs, codes, support)
        return physical + conservation


@torch.no_grad()
def coverage(batch: Batch, shape: tuple[int, int], peaks: int) -> Tensor:
    """Peak-identity sets. A second witness cannot increase a peak's incidence."""
    b, width = shape
    keys = batch.candidate[batch.edge] * peaks + batch.hit[:, 0].int()
    dense = torch.zeros(b * width * peaks, device=keys.device, dtype=torch.int32)
    dense.index_add_(0, keys, batch.hit_live.int())
    return dense.view(b, width, peaks) != 0


def class_loss(logits: Tensor, support: Tensor, target: Tensor, active: Tensor) -> Tensor:
    """Proper conditional likelihood within the true key's incidence class.

    Class membership is computed on every drawing before consulting the
    outcome. The target participates only in this training loss. Missing
    outcomes have a zero gradient even when the first slot is padded.
    """
    keep = active & (target < logits.shape[1])
    safe = torch.where(keep, target, 0)
    own = support.gather(1, safe[:, None, None].expand(-1, 1, support.shape[2]))
    equivalent = (own == support).all(2)
    z = logits.masked_fill(~equivalent, -torch.inf)
    z = torch.where(keep[:, None], z, 0)
    ce = F.cross_entropy(z, safe, reduction="none")
    return torch.where(keep, ce, 0).sum()
