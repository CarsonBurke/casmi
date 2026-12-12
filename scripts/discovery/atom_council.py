"""Full candidate competition over peak-level explanations."""

import torch
from torch import nn

from casmi.inverse import atom_assignment, atom_partition
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_recurrence as prior
from scripts.discovery import atom_segment as segment

NAME = "council"
MODULES = (prior, *prior.MODULES, segment, *segment.MODULES, atom_partition)
CONTROLS = dict(atom="independent", ion="uniform", joint="isolated")
inputs = segment.inputs


class Competition(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Linear(128, 4, bias=False)
        self.read = nn.Sequential(
            nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4, bias=False)
        )
        with torch.no_grad():
            self.read[-1].weight.mul_(0.15)

    def forward(self, field, probe, influence, score, live, controls=False):
        b, k, p, c = field.shape
        # The same ion is compared across candidate structures. The global
        # competition and the posterior over likely molecules need not agree.
        uniform = live.float() / live.sum(1, keepdim=True).clamp_min(1)
        posterior = (score * 0.5).masked_fill(~live, -1e6).softmax(1) * live
        weights = torch.stack((uniform, posterior), 1)
        pool = (weights @ field.flatten(2)).view(b, 2, p, c)
        channel = self.channel(probe.flatten(2))
        cues = torch.cat((channel, (1 + influence * p).log()), -1).to(field.dtype)

        def read(broad, narrow):
            x = torch.cat((field, field - broad, field - narrow, cues[:, None].expand(-1, k, -1, -1)), -1)
            bids = self.read(x)
            return score + 8 * (bids * influence[:, None]).sum((2, 3))

        joint = read(pool[:, :1], pool[:, 1:])
        if controls:
            return joint, score, read(pool[:, :1], pool[:, :1]), read(field, field)
        return (joint,)


class Reader(prior.Reader):
    def __init__(self, net):
        super().__init__(net)
        self.competition = Competition().to(net.background.device)

    def scores(self, z, s, controls=False):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        probes = s.probe.transpose(1, 2)
        sites = z.sites.reshape(b * k, n, h * d)
        one, extra, tri = z.table
        support = reader.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(support, one, extra, tri, z.ids, s.query)

        def logits(keys):
            x = keys.view(b, k * n, h, d).permute(0, 2, 3, 1)
            dots = (probes @ x).view(b, h, p, k, n)
            return segment.paired.Bias.apply(dots, support, d**0.5)

        atom = z.prior.view(b, k)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        original = logits(sites)
        assignment = atom_assignment.Assignment.apply(original, z.valid, d**-0.5)
        values = self.update.project(s.probe.flatten(2)).view(b, p, h, d)
        values = (values * (s.influence[..., None] * 32).to(values.dtype)).transpose(1, 2)
        delivered = assignment.flatten(3).transpose(2, 3) @ values
        messages = delivered.transpose(1, 2).reshape(b * k, n, h * d)

        updated = logits(sites + self.update(sites, messages))
        part = atom_partition.Partition.apply
        value = part(updated, z.valid, d**-0.5)
        # Physical multiplicity without the chemical similarity scores.
        count = part(segment.paired.Bias.apply(torch.zeros_like(original), support, d**0.5), z.valid, d**-0.5)
        pooled = (value * s.influence[:, None]).sum(2)
        initial = ion + self.core.response(pooled).squeeze(-1).float() * 8
        field = torch.cat((value, count), -1).to(sites.dtype)
        live = z.valid.view(b, k, n).any(-1)
        return atom, ion, *self.competition(field, s.probe, s.influence, initial, live, controls)


def model():
    return Reader(reader.base.AtomIon())
