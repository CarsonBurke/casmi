"""Decompose structural, detector-wide and local fragmentation evidence."""

import torch
from torch import nn

from casmi.inverse import atom_fields, atom_ion, atom_links


class Pool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.reduce = nn.Sequential(atom_ion.Norm(d), nn.Linear(d, 64), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(128, 128), atom_ion.Residual(128), nn.Linear(128, 1))

    def forward(self, x, valid):
        v = self.reduce(x).float()
        z = v.masked_fill(~valid[..., None], 0).sum(1)
        peak = v.masked_fill(~valid[..., None], -1e4).amax(1)
        peak = torch.where(valid.any(1, keepdim=True), peak, 0.0)
        return self.score(torch.cat((z * 0.2, peak), -1)).flatten().float()


class Reader(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.atom = nn.Embedding(288, 16)
        self.link = nn.Embedding(17, 4, padding_idx=0)
        with torch.no_grad():
            self.link.weight[1:].mul_(0.25).add_(0.6)
        self.local = nn.Linear(32, d, bias=False)
        self.start = nn.Linear(144 + 32, d, bias=False)
        self.common = nn.ModuleList(atom_ion.BondBlock(d) for _ in range(3))
        self.refine = nn.ModuleList(atom_ion.BondBlock(d) for _ in range(2))
        self.a = Pool(d)
        self.b = nn.Sequential(
            nn.Linear(32, 128), atom_ion.Residual(128), atom_ion.Residual(128), nn.Linear(128, 1)
        )
        self.d = Pool(d)
        prior = torch.zeros(32, dtype=torch.bool)
        for start, end in [(0, 3), (6, 9), (15, 21), (31, 32)]:
            prior[start:end] = True
        self.register_buffer("prior", prior)
        scale = torch.full((32,), 64.0)
        scale[14:18] = 4.0
        scale[22:26] = 0.5
        self.register_buffer("scale", scale)

    def forward(self, g, sites, global_):
        # Blocks see no coordinates associated with the list or the storage offset.
        local = (sites.float() * torch.where(self.prior, 8.0, 128.0)).asinh()
        fields = atom_fields.lookup(g.atom, self.atom.weight)
        x = self.start(torch.cat((fields, (local * self.prior).to(fields.dtype)), -1))
        adj = atom_links.adjacency(g, self.link.weight, x.dtype)
        for layer in self.common:
            x = layer(x, adj)
        a = self.a(x, g.valid)
        raw = global_.float()
        b = self.b((self.scale * raw).asinh()).flatten().float()
        x = x + self.local(local * (~self.prior))
        for layer in self.refine:
            x = layer(x, adj)
        d = self.d(x, g.valid)
        return a, b, d, 4 * (raw[:, 22] + raw[:, 23])


def updates(scores):
    a, b, d, raw = scores
    return torch.stack((a, b, b + d, d, a + b, a + b + d, raw))
