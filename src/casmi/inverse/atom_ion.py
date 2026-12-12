"""Local atom and ion evidence with independent generative supervision."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import atom_fields, atom_links, atom_reduce


class Norm(nn.Module):
    """FP32 reductions, preserving BF16 activations across the layer boundary."""

    def __init__(self, width):
        super().__init__()
        self.width = (width,)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return F.layer_norm(x, self.width)


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up = nn.Sequential(Norm(d), nn.Linear(d, 3 * d, bias=False), nn.GELU(approximate="tanh"))
        self.down = nn.Linear(3 * d, d, bias=False)
        with torch.no_grad():
            self.down.weight.mul_(0.35)

    def forward(self, x):
        return x + self.down(self.up(x))


class ScanBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.project = nn.Sequential(Norm(d), nn.Linear(d, 3 * d, bias=False))
        self.mix = nn.Linear(d, d, bias=False)
        self.ff = Residual(d)

    def forward(self, x):
        q, k, v = self.project(x).view(*x.shape[:2], 3, -1, 64).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.ff(x + self.mix(y.transpose(1, 2).flatten(2)))


class BondBlock(nn.Module):
    """Exchange typed messages and retain the central atom's residual state."""

    def __init__(self, d):
        super().__init__()
        self.input = nn.Sequential(Norm(d), nn.Linear(d, d, bias=False))
        self.output = nn.Linear(d, d, bias=False)
        self.ff = Residual(d)

    def forward(self, x, adj):
        v = self.input(x).unflatten(-1, (adj.size(1), -1)).transpose(1, 2)
        message = (adj @ v).transpose(1, 2).flatten(2)
        return self.ff(x + self.output(message))


class Molecules(NamedTuple):
    vector: torch.Tensor
    prior: torch.Tensor
    sites: torch.Tensor
    valid: torch.Tensor


class Spectra(NamedTuple):
    vector: torch.Tensor
    probe: torch.Tensor
    influence: torch.Tensor


class AtomIon(nn.Module):
    def __init__(self, d=192, graph_layers=6, scan_layers=4, heads=4):
        super().__init__()
        if d % 64 or d % heads:
            raise ValueError("incompatible width")
        self.heads = heads
        self.d = d
        # Nine disjoint atom vocabularies. Concatenation avoids a wide embedding per field.
        self.atom = nn.Embedding(9 * 32, 16)
        self.start = nn.Linear(9 * 16, d, bias=False)
        self.link = nn.Embedding(17, heads, padding_idx=0)
        with torch.no_grad():
            self.link.weight[1:].mul_(0.25).add_(0.65)
        self.graph_layers = nn.ModuleList(BondBlock(d) for _ in range(graph_layers))
        self.graph_norm = Norm(d)
        self.read_graph = nn.Sequential(nn.Linear(d, d), Residual(d), Norm(d))
        self.graph_score = nn.Linear(d, 1)
        self.keys = nn.Linear(d, heads * 32, bias=False)
        self.ion = nn.Embedding(49153, 64, padding_idx=49152)
        self.adduct = nn.Embedding(24, 16)
        self.register_buffer("frequency", torch.logspace(-2, 2.5, 16) * 6.283185307)
        self.start_ion = nn.Linear(64 * 2 + 64 + 16 + 16, d, bias=False)
        self.spectral = nn.Sequential(*(ScanBlock(d) for _ in range(scan_layers)), Norm(d))
        self.read_scan = nn.Sequential(nn.Linear(d, d), Residual(d), Norm(d))
        self.probes = nn.Linear(d, heads * 32, bias=False)
        self.activity = nn.Linear(d, heads, bias=False)
        self.response = nn.Sequential(nn.Linear(heads, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))
        self.decode = nn.Linear(d, 49152, bias=False)
        nn.init.normal_(self.decode.weight, std=0.04)
        self.register_buffer("background", torch.zeros(49152))

    def molecules(self, g):
        x = self.start(atom_fields.lookup(g.atom, self.atom.weight))
        edge = atom_links.adjacency(g, self.link.weight, x.dtype)
        for block in self.graph_layers:
            x = block(x, edge)
        x = self.graph_norm(x)
        pooled = (x * g.valid[..., None]).sum(1) / g.valid.sum(1, keepdim=True).clamp_min(1)
        vector = self.read_graph(pooled)
        prior = self.graph_score(vector).squeeze(-1).float()
        keys = self.keys(x).unflatten(-1, (self.heads, 32))
        return Molecules(F.normalize(vector.float()), prior, keys, g.valid)

    def measurements(self, p):
        fragments = fine(p.mz, 500, 1200, 32768)
        losses = (32768 + fine(p.loss, 250, 600, 16384)).masked_fill(p.loss <= 0.55, 49152)
        phase = torch.stack((p.mz, p.loss), -1)[..., None] * self.frequency
        shape = torch.cat((phase.sin(), phase.cos()), -1).flatten(2)
        inp = torch.cat((self.ion(fragments), self.ion(losses), shape, self.adduct(p.adduct), p.context), -1)
        x = self.spectral(self.start_ion(inp))
        vector = self.read_scan(x.mean(1))
        return Spectra(
            F.normalize(vector.float()),
            self.probes(x).unflatten(-1, (self.heads, 32)),
            self.activity(x).float().softmax(1),
        )

    def local(self, z, s):
        # One GEMM per query/head for all viable molecule–ion pairs.
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        L = z.valid.shape[1]
        keys = z.sites.view(b, k * L, h, d).permute(0, 2, 3, 1)
        dots = (s.probe.transpose(1, 2) @ keys).view(b, h, p, k, L)
        evidence = atom_reduce.evidence(dots, z.valid, s.influence, scale=d**-0.5)
        return self.response(evidence).squeeze(-1).float() * 8

    def scores(self, z, s):
        b = len(s.vector)
        atom = z.prior.view(b, -1)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, -1, self.d)).sum(-1)
        joint = ion + self.local(z, s)
        return atom, ion, joint


def fine(mass, first, second, width):
    x = mass.clamp_min(0)
    index = torch.where(
        x < first,
        x * 50,
        torch.where(
            x < second, first * 50 + (x - first) * 10, first * 50 + (second - first) * 10 + x - second
        ),
    )
    return (index + 0.5).long().clamp_max(width - 1)


def objectives(net, z, s, scores, valid, live, fine_index, fine_weight):
    """First item is the positive. No slot position or label enters either encoder."""
    candidate = torch.stack(scores).masked_fill(~valid[None], -1.0e6)
    choice = (candidate.logsumexp(2) - candidate[:, :, 0]) * live
    true = z.vector.reshape(len(s.vector), -1, net.d)[:, 0]
    logits = (s.vector @ true.T).float() * 32
    joint = logits.masked_fill(~live[:, None] | ~live[None, :], -1.0e6)
    pairs = ((joint.logsumexp(1) + joint.logsumexp(0)) * 0.5 - joint.diagonal()) * live
    raw = net.decode(50 * true).float() + net.background
    w = fine_weight.float().masked_fill(fine_index >= 49152, 0.0)
    w = w / w.sum(1, keepdim=True).clamp_min(1.0e-12)
    ion = -(raw.log_softmax(1).gather(1, fine_index.clamp_max(49151)) * w).sum(1) * live
    return torch.cat((choice.sum(1), torch.stack((pairs.sum(), ion.sum())))) / live.sum().clamp_min(1)
