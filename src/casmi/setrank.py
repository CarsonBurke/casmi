"""Permutation-equivariant spectral reranking over metric-key representatives."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.setrank_features import EDIT_MEASURED, MAX_CANDIDATES, ONE_EDIT, SHARED_SCAFFOLD, TWO_EDITS


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.bias = nn.Linear(6, heads, bias=False)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width))

    def forward(self, x: Tensor, pairs: Tensor, valid: Tensor) -> Tensor:
        batch, size, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, size, 3, self.heads, width // self.heads).permute(
            2, 0, 3, 1, 4,
        )
        bias = self.bias(pairs).permute(0, 3, 1, 2).masked_fill(~valid[:, None, None, :], -torch.inf)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, size, width))
        return x + self.ff(x)


def _available(x: Tensor) -> Tensor:
    finite = x.isfinite()
    return torch.cat((torch.where(finite, x, 0), finite.to(x.dtype)), dim=-1)


def _contrasts(readers: Tensor, valid: Tensor) -> Tensor:
    """Return reader levels, within-list contrasts and explicit availability."""
    finite = readers.isfinite() & valid[..., None]
    x = torch.where(finite, readers, 0).float()
    count = finite.sum(dim=1, keepdim=True).clamp_min(1)
    centered = torch.where(finite, x - x.sum(dim=1, keepdim=True) / count, 0)
    scale = (centered.square().sum(dim=1, keepdim=True) / count + 1e-6).rsqrt()
    return torch.cat((x, centered * scale, finite), dim=-1)


class SetRank(nn.Module):
    """Score a set of up to 128 keys and an explicit omitted-truth outcome.

    Inputs contain scaled reader channels, structural descriptors and spectrum
    summaries. Reader embeddings can be appended to candidate descriptors.
    Appending a channel changes the input width and requires fitting new
    weights. None of the inputs carry candidate origin or position.

    `formula` has nonnegative formula codes and -1 padding. `similarity` is
    packed uint8 Tanimoto (round(255 * similarity)); `relations` carries
    the scaffold and edit bits. Unknown edit distance has EDIT_MEASURED off.
    The output has one fp32 logit per input slot plus a final omission logit.
    """

    def __init__(self, readers: int, candidate_features: int, spectrum_features: int, *,
                 width: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads or layers < 0:
            raise ValueError("width must be a positive multiple of heads and layers must be nonnegative")
        self.candidate = nn.Sequential(nn.Linear(3 * readers + 2 * candidate_features, width), nn.GELU(),
                                       nn.Linear(width, width))
        self.spectrum = nn.Linear(2 * spectrum_features, width)
        self.attention = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.omitted = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 1))

    def forward(self, readers: Tensor, candidates: Tensor, spectrum: Tensor, formula: Tensor,
                similarity: Tensor, relations: Tensor) -> Tensor:
        if not 0 < readers.shape[1] <= MAX_CANDIDATES:
            raise ValueError(f"expected 1 to {MAX_CANDIDATES} candidate slots")
        valid = formula >= 0
        candidates = torch.where(valid[..., None], candidates, 0)
        context = self.spectrum(_available(spectrum))
        x = self.candidate(torch.cat((_contrasts(readers, valid), _available(candidates)), dim=-1))
        x = x + context[:, None, :]
        if self.attention:
            same_formula = formula[:, :, None] == formula[:, None, :]
            edit_known = (relations & EDIT_MEASURED) != 0
            pairs = torch.stack((
                similarity.float() / 255,
                (relations & SHARED_SCAFFOLD) != 0,
                edit_known & ((relations & ONE_EDIT) != 0),
                edit_known & ((relations & TWO_EDITS) != 0),
                edit_known,
                same_formula,
            ), dim=-1)
            for layer in self.attention:
                x = layer(x, pairs, valid)
        with torch.autocast(readers.device.type, enabled=False):
            scores = self.score(x.float()).squeeze(-1).masked_fill(~valid, -torch.inf)
            pooled = x.float().masked_fill(~valid[..., None], 0).sum(dim=1) / valid.sum(1, keepdim=True).clamp_min(1)
            missed = self.omitted(torch.cat((context.float(), pooled), dim=-1))
        return torch.cat((scores, missed), dim=1)
