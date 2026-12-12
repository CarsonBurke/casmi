"""Normalized detector likelihood via two exactly reflected coordinate systems."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import atom_fields, atom_ion, atom_links


class Coordinates(NamedTuple):
    context: torch.Tensor
    nominal: torch.Tensor
    defect: torch.Tensor
    weak: torch.Tensor


def coordinates(peaks, width=2048, ticks=512):
    c = peaks.context
    # No measured product mass or mass-derived feature enters the conditioning vector.
    context = torch.cat((c[..., :2], c[..., 4:6], c[..., 7:10], c[..., 13:14]), -1)
    precursor = (c[..., 4] * (500 * ticks)).round().long()
    product = (peaks.mz * ticks).round().long()
    pair = torch.stack((product, precursor - product), -1) + ticks // 2
    nominal = (pair // ticks) % width
    weak = c[..., 0] < 0.1 * c[..., 0].amax(1, keepdim=True)
    return Coordinates(context, nominal, pair % ticks, weak)


def logp(logits, labels):
    return logits.float().log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)


class Emission(NamedTuple):
    gate: torch.Tensor
    coarse: torch.Tensor
    fine: torch.Tensor

    def joint(self):
        return (self.gate + self.coarse + self.fine).logsumexp(-1)


class Decoder(nn.Module):
    """Sample orientation, mass block, nominal position, and finally mass defect."""

    def __init__(self, d=128, blocks=32, span=64, ticks=512):
        super().__init__()
        self.blocks = blocks
        self.span = span
        self.adduct = nn.Embedding(24, 24)
        self.condition = nn.Sequential(nn.Linear(32, d), atom_ion.Residual(d))
        self.orientation = nn.Linear(d, 2)
        self.band = nn.Linear(d, 2 * blocks)
        self.band_embedding = nn.Embedding(2 * blocks, d)
        self.offset = nn.Linear(d, span)
        self.mass_embedding = nn.Embedding(2 * blocks * span, d)
        self.defect = nn.Linear(d, ticks)
        self.keys = nn.Linear(d, 2 * d, bias=False)
        self.middle = atom_ion.Residual(d)
        self.final = nn.Sequential(atom_ion.Residual(d), atom_ion.Residual(d), atom_ion.Norm(d))
        self.register_buffer("side", torch.arange(2))

    def forward(self, graph, sites, valid, condition, nominal, defect):
        # Reuse the same site keys for the entire acquisition.
        key, value = self.keys(sites).chunk(2, -1)
        state = graph[:, None] + condition
        gate = self.orientation(state).float().log_softmax(-1)
        band = nominal // self.span
        coarse = logp(self.band(state).unflatten(-1, (2, self.blocks)), band)
        address = band + self.side * self.blocks
        middle = self.middle(state[:, :, None] + self.band_embedding(address).to(state.dtype))
        coarse = coarse + logp(self.offset(middle), nominal % self.span)
        token = address * self.span + nominal % self.span
        query = middle + self.mass_embedding(token).to(middle.dtype)
        # An empty padded graph is ignored at issuance. Make attention finite there too.
        attention = F.scaled_dot_product_attention(
            query.flatten(1, 2)[:, None], key[:, None], value[:, None], attn_mask=valid[:, None, None]
        )
        out = self.final(query + attention.reshape_as(query))
        return Emission(gate, coarse, logp(self.defect(out), defect))


class Model(nn.Module):
    def __init__(self, d=192, h=128):
        super().__init__()
        self.atom = nn.Embedding(9 * 32, 16)
        self.start = nn.Linear(9 * 16, d, bias=False)
        self.link = nn.Embedding(17, 4, padding_idx=0)
        with torch.no_grad():
            self.link.weight[1:].mul_(0.25).add_(0.65)
        self.blocks = nn.ModuleList(atom_ion.BondBlock(d) for _ in range(7))
        self.site = nn.Sequential(atom_ion.Norm(d), nn.Linear(d, h))
        self.pool = nn.Sequential(atom_ion.Residual(h), atom_ion.Norm(h))
        self.decoder = Decoder(h)

    def molecules(self, item):
        (g, _, _), prior = item
        x = self.start(atom_fields.lookup(g.atom, self.atom.weight))
        adj = atom_links.adjacency(g, self.link.weight, x.dtype)
        for layer in self.blocks:
            x = layer(x, adj)
        sites = self.site(x)
        pooled = (sites * g.valid[..., None]).sum(1) / g.valid.sum(1, keepdim=True).clamp_min(1)
        return atom_ion.Molecules(self.pool(pooled), prior, sites, g.valid)

    def observe(self, p):
        x = coordinates(p)
        cue = self.decoder.condition(torch.cat((self.decoder.adduct(p.adduct), x.context), -1))
        return x._replace(context=cue)

    def emit(self, z, view):
        k = len(z.vector) // len(view.context)
        obs = [x if k == 1 else x.repeat_interleave(k, 0) for x in view[:3]]
        return self.decoder(z.vector, z.sites, z.valid, *obs)
