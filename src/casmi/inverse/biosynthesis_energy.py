"""An extensive energy over interacting atom environments with no row or source features."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def drawing(sites):
    """Expand compact sites once. Encode adjacent bond-order counts and a weighted neighborhood."""
    atom = sites[..., :4].long()
    tags = sites[..., 4:].long()
    z, h, state, ring = atom.unbind(-1)
    fields = (
        z - 1,
        h & 7,
        (h >> 3).clamp(7, 9) - 7,
        state & 7,
        (state >> 3) & 1,
        (state >> 4) & 3,
        (ring & 15).clamp_max(9),
        (ring >> 4).clamp_max(4),
        state >> 6,
    )
    dims = (16, 8, 3, 8, 2, 4, 10, 5, 4)
    features = torch.zeros((*z.shape, 64), dtype=torch.uint8, device=z.device)
    j = 0
    for x, k in zip(fields, dims, strict=True):
        features[..., j : j + k].scatter_(-1, x.clamp_min(0).unsqueeze(-1), 1)
        j += k
    for order in range(4):
        features[..., j + order] = ((tags > 0) & (tags >> 6 == order)).sum(-1)
    features.masked_fill_((z == 0)[..., None], 0)
    edges = torch.zeros((*z.shape, 49), dtype=torch.uint8, device=z.device)
    # Reserve column 48 for absent edges. Repeated padding writes have the same value.
    edges.scatter_(-1, ((tags & 63) - 1).masked_fill(tags == 0, 48), (1 + (tags >> 6)).byte())
    return features, edges[..., :48].contiguous()


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Linear(width, width * 2, bias=False)
        self.update = nn.Linear(width * 2, width, bias=False)

    def forward(self, x, adj):
        # Distinct self and neighbor projections, one local mixing GEMM.
        self_part, messages = self.local(self.norm(x)).chunk(2, -1)
        joined = torch.cat((self_part, torch.bmm(adj, messages)), dim=-1)
        return x + self.update(F.silu(joined))


class Energy(nn.Module):
    def __init__(self, width=64, depth=6):
        super().__init__()
        self.embed = nn.Linear(64, width, bias=False)
        self.blocks = nn.ModuleList(Layer(width) for _ in range(depth))
        self.read = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1, bias=False)
        )
        self.register_buffer("bond", torch.tensor([0.0, 0.5, 1.0, 1.5, 0.75]))

    def forward(self, features, adj):
        x = self.embed(features.to(self.embed.weight.dtype))
        matrix = self.bond[adj.long()].to(x.dtype)
        for layer in self.blocks:
            x = layer(x, matrix)
        live = features[..., :16].sum(-1) > 0
        return (self.read(x).squeeze(-1).float() * live).sum(-1)
