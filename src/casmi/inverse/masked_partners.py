"""Learn attachment context from disconnected molecular components, without ion data."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import atom_fields, atom_ion, atom_links

TRUNK = ("atom", "start", "link", "graph_layers", "graph_norm")


def disconnect(g, rows):
    """Drop hidden edges in both directions. The only signal about a port is its original atom fields."""
    cut = rows[:, :2].long().clamp_max(g.bond.size(1) - 1)
    # For a single cut, hide the same edge twice. A legal graph may fill its last slot.
    cut = torch.stack((cut[:, 0], torch.where(rows[:, 1] == 255, cut[:, 0], cut[:, 1])), 1)
    hide = torch.zeros_like(g.bond, dtype=torch.bool).scatter_(1, cut, True)
    return g._replace(
        src=g.src.masked_fill(hide, 0), dst=g.dst.masked_fill(hide, 0), bond=g.bond.masked_fill(hide, 0)
    )


def ports(x, rows):
    # The two disconnected decorations are a,d. Anchors b,c belong to the central component.
    endpoints = rows[:, 2:6].long()
    return x.gather(1, endpoints[..., None].expand(-1, -1, x.shape[-1]))


class Compatibility(nn.Module):
    """Symmetric indefinite inner product. Identical anchors force zero switch margin."""

    def __init__(self, d):
        super().__init__()
        self.head = nn.Sequential(atom_ion.Norm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 128))

    def forward(self, x):
        v = self.head(x).view(len(x), 2, 2, 2, 64)
        v = F.normalize(v.float(), dim=-1)
        tips = v[:, :, 0].flatten(-2)
        anchors = v[:, :, 1].flip(-2).flatten(-2)
        # (tip_1 − tip_2) dot (anchor_1 − anchor_2) is the observed-vs-swapped logit.
        margin = ((tips[:, 0] - tips[:, 1]) * (anchors[:, 0] - anchors[:, 1])).sum(-1) * 16
        return margin, tips, anchors


class Partners(nn.Module):
    def __init__(self):
        super().__init__()
        template = atom_ion.AtomIon()
        for name in TRUNK:
            setattr(self, name, getattr(template, name))
        self.full = Compatibility(template.d)
        self.local = Compatibility(template.d)

    def trunk(self):
        return {k: v for k, v in self.state_dict().items() if k.split(".")[0] in TRUNK}

    def forward(self, g, rows):
        g = disconnect(g, rows)
        x = self.start(atom_fields.lookup(g.atom, self.atom.weight))
        edge = atom_links.adjacency(g, self.link.weight, x.dtype)
        x = self.graph_layers[0](x, edge)
        local, _, _ = self.local(ports(x.detach(), rows))
        for layer in self.graph_layers[1:]:
            x = layer(x, edge)
        margin, tips, anchors = self.full(ports(self.graph_norm(x), rows))
        logits = (tips.flatten(0, 1) @ anchors.flatten(0, 1).T).float() * 16
        return margin, local, logits


def objective(output, rows):
    margin, local, logits = output
    valid = rows[:, :2] != 255
    paired = valid[:, 1]
    live = valid.flatten()
    raw = logits.masked_fill(~live[:, None] | ~live[None, :], -1.0e6)
    nce = 0.5 * (raw.logsumexp(1) + raw.logsumexp(0)) - raw.diagonal()
    nce = (nce * live).sum() / live.sum().clamp_min(1)
    denominator = paired.sum().clamp_min(1)
    switch = (F.softplus(-margin) * paired).sum() / denominator
    short = (F.softplus(-local) * paired).sum() / denominator
    return torch.stack((nce, switch, short))
