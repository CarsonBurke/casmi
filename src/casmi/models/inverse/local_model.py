"""Factorized catalogue scoring with interactions before the first channel sum."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import isomer, refit

# refit_spectra_features.BASE boundaries 0, 1, 2, 4, 8. Keep the physical
# order, so each projection reads a contiguous slice of the original table.
SPECTRAL_CHANNELS = (32768, 16384, 4096, 12288)


class ChannelCross(nn.Module):
    """Keep the additive path and expose three distinct second-order features."""

    def __init__(self, norm: nn.LayerNorm):
        super().__init__()
        (hidden,) = norm.normalized_shape
        self.norm = norm
        self.mix = nn.Linear(3 * hidden, hidden, bias=False)
        self.gain = nn.Parameter(torch.full((hidden,), 0.25))

    def forward(self, a: Tensor, b: Tensor, c: Tensor, d: Tensor, bias: Tensor | None = None):
        left, right = a + b, c + d
        total = left + right
        if bias is not None:
            total = total + bias
        # Preserve differences in the weak channels. A zero interaction
        # (e.g. no neutral losses) must stay zero after normalization.
        products = torch.stack((a * b, c * d, left * right), dim=-2)
        features = F.layer_norm(products, self.norm.normalized_shape, eps=1e-8)
        return self.norm(total) + self.gain * self.mix(features.flatten(-2))


class _StructureInput(nn.Module):
    """Reuse each first-layer weight once across a full fingerprint projection."""

    def __init__(self, sizes: tuple[int, ...], first: nn.Linear, norm: nn.LayerNorm):
        super().__init__()
        self.sizes = sizes
        self.first = first
        self.cross = ChannelCross(norm)

    def forward(self, bits: Tensor) -> Tensor:
        slices = zip(bits.split(self.sizes, dim=-1), self.first.weight.split(self.sizes, dim=1), strict=True)
        return self.cross(*(F.linear(x, w) for x, w in slices), bias=self.first.bias)


class LocalModel(isomer.Isomer):
    """Two independent encoders with the catalogue score and negative gradient."""

    def __init__(
        self,
        *,
        spectral_channels: tuple[int, ...] = SPECTRAL_CHANNELS,
        channels: tuple[int, ...] = isomer.CHANNELS,
        hidden: int = refit.HIDDEN,
    ):
        if len(spectral_channels) != 4 or len(channels) != 4 or min(spectral_channels) < 1:
            raise ValueError("expected four nonempty groups in each tower")
        super().__init__("catalogue", width=sum(spectral_channels), hidden=hidden, channels=channels)
        self.spectral_channels = spectral_channels
        # Keep exactly the original (pre-cross) initialization on both towers.
        self.spectral_cross = ChannelCross(self.encoder[0])
        self.encoder = nn.Sequential(*list(self.encoder)[1:])
        first, norm, residual, last = self.structure
        self.structure = nn.Sequential(_StructureInput(channels, first, norm), residual, last)

    def project(self, indices: Tensor, weights: Tensor, *, kernel: str = "dense") -> Tensor:
        tables = self.mass.split(self.spectral_channels, dim=0)
        if kernel == "dense":
            width = self.mass.shape[0]
            # Padding occupies the same aligned, discarded slot as refit.Inverse.
            dense = weights.new_zeros((len(weights), width + 16))
            dense.scatter_(1, indices, weights)
            values = dense[:, :width].split(self.spectral_channels, dim=1)
            return self.spectral_cross(*(x @ table for x, table in zip(values, tables, strict=True)))
        if kernel != "bag":
            raise ValueError(f"unknown projection {kernel!r}")
        # Sparse reference, with the original static row count for graph replay.
        parts = []
        offset = 0
        for table in tables:
            local = indices - offset
            outside = (local < 0) | (local >= len(table))
            parts.append(
                F.embedding_bag(
                    local.masked_fill(outside, 0),
                    table.to(weights.dtype),
                    per_sample_weights=weights.masked_fill(outside, 0),
                    mode="sum",
                )
            )
            offset += len(table)
        return self.spectral_cross(*parts)
