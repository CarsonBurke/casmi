"""Cut chemistry and sparse parent/child messages over exact graph fragments."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS


def _read(tokens, index):
    return tokens.gather(-2, index[..., None].expand(*index.shape, tokens.shape[-1]))


class CascadeMessages(nn.Module):
    """Bidirectional fragmentation, complement and same-formula competition."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Linear(5 * width, width)
        self.out = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width),
        )

    def forward(self, state, parent, complement, formula, valid):
        h = self.norm(state).masked_fill(~valid[..., None], 0.)
        up = torch.zeros_like(h)
        down = torch.zeros_like(h)
        up_count = torch.zeros_like(valid, dtype=torch.float32)
        down_count = torch.zeros_like(up_count)
        for ids in parent.unbind(-1):
            at = ids.clamp_min(0).long()
            live = (ids >= 0) & valid & valid.gather(-1, at)
            up = up + _read(h, at).masked_fill(~live[..., None], 0.)
            down = down.scatter_add(-2, at[..., None].expand_as(h), h.masked_fill(~live[..., None], 0.))
            up_count = up_count + live
            down_count = down_count.scatter_add(-1, at, live.float())
        up = up / up_count.clamp_min(1.)[..., None]
        down = down / down_count.clamp_min(1.)[..., None]

        group = formula.clamp_min(0).long()
        count = torch.zeros_like(up_count).scatter_add(-1, group, valid.float()).gather(-1, group)
        peers = torch.zeros_like(h).scatter_add(-2, group[..., None].expand_as(h), h)
        peers = (_read(peers, group) - h) / (count - 1.).clamp_min(1.)[..., None]
        complements = _read(h, complement.clamp_min(0).long()).masked_fill(~(complement >= 0)[..., None], 0.)
        update = self.out(F.gelu(self.mix(torch.cat((h, up, down, complements, peers), -1))))
        state = state + update
        return (state + self.ffn(state)).masked_fill(~valid[..., None], 0.)


class CutCascadeEncoder(nn.Module):
    """Encode directed native cut bonds once per endpoint role and pool their fragment contributions."""

    def __init__(self, atom_width, width):
        super().__init__()
        cut_width = min(width, 32)
        self.inside = nn.Linear(atom_width, cut_width, bias=False)
        self.outside = nn.Linear(atom_width, cut_width, bias=False)
        self.bond = nn.ModuleList(nn.Embedding(n, cut_width) for n in (5, 2, 2))
        self.cut = nn.Linear(cut_width, width, bias=False)
        self.cut_count = nn.Embedding(4, width)
        self.formula = nn.Linear(2 * len(ELEMENTS), width)
        self.global_state = nn.Linear(atom_width, width, bias=False)
        self.atom_read = nn.Linear(atom_width, width, bias=False)
        self.atom_weight = nn.Linear(atom_width, 1)
        self.pool = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(CascadeMessages(width) for _ in range(2))

    def forward(self, state, mol, membership, valid, counts, geometry):
        edges = geometry.frag_cut_edges.long()
        ends = edges[..., :2].clamp_min(0)
        u, v = ends.unbind(-1)
        u_in, v_in = membership.gather(-1, u), membership.gather(-1, v)
        h_in = self.inside(mol.h_atom)
        h_out = self.outside(mol.h_atom)

        def endpoint(h, atom):
            return _read(h, atom.flatten(-2)).unflatten(-2, atom.shape[-2:])

        a = endpoint(h_in, u) + endpoint(h_out, v)
        b = endpoint(h_in, v) + endpoint(h_out, u)
        oriented = torch.where((u_in == v_in)[..., None], (a + b) * .5, torch.where(u_in[..., None], a, b))
        for embedding, value in zip(self.bond, edges[..., 2:].unbind(-1), strict=True):
            oriented = oriented + embedding(value.clamp(0, embedding.num_embeddings - 1)).to(oriented.dtype)
        cuts = self.cut(F.gelu(oriented).masked_fill((edges[..., :1] < 0), 0.).sum(-2))

        atom = self.atom_read(mol.h_atom)
        inside = membership.to(atom.dtype)
        outside = (mol.atom_mask[:, :, None] & ~membership).to(atom.dtype)
        weight = (3. * self.atom_weight(mol.h_atom).tanh()).exp().to(atom.dtype)
        attended = (inside @ (atom * weight)) / (inside @ weight).clamp_min(1e-5)
        outside_mean = (outside @ atom) / outside.sum(-1, keepdim=True).clamp_min(1.)
        pooled = self.pool(torch.cat((attended, outside_mean), -1))
        state = state + pooled + cuts + self.cut_count(geometry.frag_cuts.long().clamp(0, 3))
        state = state + self.global_state(mol.h_mol)[:, :, None]
        if counts is not None:
            counts = counts.float().clamp_min(0.)
            state = state + self.formula(torch.cat((counts.log1p(), (counts > 0).float()), -1))
        state = self.norm(state).masked_fill(~valid[..., None], 0.)
        for block in self.blocks:
            state = block(state, geometry.frag_parent, geometry.frag_complement, geometry.frag_formula, valid)
        return state
