"""A normalized charged-component model of two mass measurements per ion."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from casmi import chem
from casmi.inverse import atom_fields, atom_ion, atom_links, poly_cuda, poly_stack

SIZE = 2048
BINS = SIZE // 2 + 1
RATE = 243.719
MODES = 3


def phase_table(mass):
    """Evaluate both characteristic functions in double precision once."""
    frequencies = np.arange(BINS, dtype=np.float64) * (-2 * np.pi / SIZE)
    coordinates = np.stack((np.rint(mass), mass * RATE), -1)
    return torch.from_numpy(np.exp(1j * coordinates[..., None] * frequencies).astype(np.complex64))


def molecular_phases():
    m = chem.ELEMENT_MASSES
    return phase_table((m[:, None] + m[1] * np.arange(16)).ravel())


def carrier_phases(carriers):
    elements = chem.ELEMENT_MASSES
    charge = carriers[:, 16]
    shifts = np.stack((carriers[:, :16] @ elements, charge * elements[1]), -1)
    total = shifts[..., None] - charge[:, None, None] * chem.ELECTRON + np.arange(-3, 4) * elements[1]
    return phase_table(total.reshape(len(total), 14))


def bins(mz):
    return torch.stack((mz, mz * RATE), 1).round().long() % SIZE


class Graph(NamedTuple):
    site: torch.Tensor
    valid: torch.Tensor
    mass: torch.Tensor
    summary: torch.Tensor


class Acquisition(NamedTuple):
    mz: torch.Tensor
    precursor: torch.Tensor
    adduct: torch.Tensor
    charge: torch.Tensor
    energy: torch.Tensor


class Paths(NamedTuple):
    charge: torch.Tensor
    edge: torch.Tensor
    shift: torch.Tensor
    mix: torch.Tensor
    background: torch.Tensor


def postorder(x, tree):
    return x.gather(1, tree.atom.long()[..., None].expand(-1, -1, x.size(-1)))


def factors(paths, graph, tree, mode):
    valid = graph.valid
    if mode == "stationary":
        charge = valid.float() / valid.sum(1, keepdim=True).clamp_min(1)
        q = charge[..., None].expand_as(paths.charge)
    else:
        q = paths.charge
    n = tree.parent.size(1)
    order = torch.arange(n, device=valid.device)
    present = order < valid.sum(1, keepdim=True)
    charge = postorder(q, tree) * present[..., None]
    active = tree.parent >= 0
    p = paths.edge * active[..., None]
    if mode == "uniform":
        p = active[..., None] * p.sum(1, keepdim=True) / active.sum(1)[:, None, None].clamp_min(1)
    return charge.transpose(1, 2).contiguous(), p.transpose(1, 2).contiguous()


class Emitter(nn.Module):
    def __init__(self, carriers, d=192, h=128):
        super().__init__()
        self.stack = False
        self.atom = nn.Embedding(9 * 32, 16)
        self.start = nn.Linear(144, d, bias=False)
        self.link = nn.Embedding(17, 4, padding_idx=0)
        with torch.no_grad():
            self.link.weight[1:].mul_(0.25).add_(0.65)
        self.blocks = nn.ModuleList(atom_ion.BondBlock(d) for _ in range(7))
        self.site = nn.Sequential(atom_ion.Norm(d), nn.Linear(d, h))
        self.adduct = nn.Embedding(24, 24)
        self.context = nn.Sequential(nn.Linear(h + 32, h), atom_ion.Residual(h), atom_ion.Norm(h))
        self.origin = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, MODES))
        self.edge = nn.Embedding(17, 32)
        self.transmit = nn.Sequential(nn.Linear(2 * h + 32, h), nn.SiLU(), nn.Linear(h, MODES))
        self.shift = nn.Sequential(atom_ion.Residual(h), nn.Linear(h, 14 * MODES))
        self.weight = nn.Linear(h, MODES + 1)
        # Learned scan-conditioned background on the same detector support.
        self.noise = nn.Sequential(nn.Linear(32, h), atom_ion.Residual(h), nn.Linear(h, 2 * SIZE))
        self.register_buffer("retention", torch.tensor([3.6, 2.1, 0.8]))
        self.register_buffer("units", molecular_phases().flatten(-2))
        self.register_buffer("carriers", carrier_phases(carriers))
        k = torch.arange(BINS, dtype=torch.float64)
        blur = torch.exp(-0.5 * (math.tau * 1.45 * k / SIZE) ** 2)
        self.register_buffer("window", torch.stack((torch.ones_like(k), blur)).float())

    def encode(self, g):
        x = self.start(atom_fields.lookup(g.atom, self.atom.weight))
        adj = atom_links.adjacency(g, self.link.weight, x.dtype)
        for layer in self.blocks:
            x = layer(x, adj)
        site = self.site(x)
        summary = (site * g.valid[..., None]).sum(1) / g.valid.sum(1, keepdim=True).clamp_min(1)
        return Graph(site, g.valid, (g.atom[..., 0] * 16 + g.atom[..., 2]).long(), summary)

    def parameters_for(self, graph, obs, tree):
        pm = obs.precursor
        ce = obs.energy
        charge = obs.charge.float()
        e = torch.where(ce > 0, ce, 0.0).sum(-1) / (ce > 0).sum(-1).clamp_min(1) / 50
        inputs = torch.stack(
            (
                pm / 500,
                pm - pm.round(),
                charge / 2,
                e,
                (e == 0).float(),
                e.square(),
                e / (pm / 500).clamp_min(0.1),
                pm.log() / 6,
            ),
            -1,
        )
        scan = torch.cat((self.adduct(obs.adduct), inputs), -1)
        context = self.context(torch.cat((graph.summary, scan), -1))
        x = graph.site + context[:, None]
        origin = self.origin(x).float().masked_fill(~graph.valid[..., None], -1e6).softmax(1)
        u = postorder(x, tree)
        v = u.gather(1, tree.parent.clamp_min(0).long()[..., None].expand_as(u))
        link = torch.cat((u + v, (u - v).abs(), self.edge(tree.bond)), -1)
        retain = (self.transmit(link).float() + self.retention).sigmoid()
        shift = self.shift(context).float().view(-1, MODES, 14).softmax(2)
        mix = self.weight(context).float().softmax(-1)
        noise = self.noise(scan).float().view(-1, 2, SIZE).softmax(-1)
        return Paths(origin, retain, shift, mix, noise)

    def spectrum(self, graph, obs, tree, paths, mode="joint"):
        q, p = factors(paths, graph, tree, mode)
        b, _, n = q.shape
        units = self.units[graph.mass.gather(1, tree.atom.long())]
        parent = tree.parent[:, None].expand(-1, MODES, -1).reshape(-1, n)
        with torch.autocast("cuda", enabled=False):
            args = (units.repeat_interleave(MODES, 0), q.flatten(0, 1), p.flatten(0, 1), parent.contiguous())
            if self.stack:
                count = graph.valid.sum(1, dtype=torch.int32).repeat_interleave(MODES)
                children = tree.children.repeat_interleave(MODES, 0)
                x = poly_stack.polynomial(*args, children, count)
            else:
                x = poly_cuda.polynomial(*args)
            carrier = torch.view_as_real(self.carriers[obs.adduct.long()]).flatten(2)
            kernel = torch.view_as_complex((paths.shift @ carrier).reshape(b, MODES, 2, BINS, 2))
            characteristic = x.view(b, MODES, 2, BINS) * kernel
            # Positive rounding guard for tiny negative FFT residuals.
            raw = torch.fft.irfft(
                (characteristic * paths.mix[:, 1:, None, None]).sum(1) * self.window, n=SIZE
            )
            law = raw.clamp_min(0) + paths.mix[:, :1, None] * paths.background + 1.0e-5 / SIZE
            return law / law.sum(2, keepdim=True)

    def forward(self, g, obs, tree):
        graph = self.encode(g)
        return self.spectrum(graph, obs, tree, self.parameters_for(graph, obs, tree))
