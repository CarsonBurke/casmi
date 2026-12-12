"""Ion yields from complete oriented reaction paths."""

import json
from time import perf_counter

import torch
from torch import nn

from casmi import usage
from casmi.inverse import atom_assignment, atom_events, atom_partition
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_segment as segment
from scripts.discovery.refit_model_data import require

NAME = "events"
MODULES = (atom_events, contest, *contest.MODULES)
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS


def features(stats, control):
    n, mass, x, y, xy, u, v, uv = stats.unbind(-1)
    if control == "separate":
        denom = mass.clamp_min(1e-6)
        xy, uv = x * y / denom, u * v / denom
    elif control == "count":
        xy = uv = mass
    elif control != "joint":
        raise ValueError(control)
    return torch.stack((n, mass, xy, uv), -1).flatten(-2).log1p()


class Reader(contest.Reader):
    def __init__(self, net):
        super().__init__(net)
        self.events = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 4)).to(self.background.device)

    def scores(self, z, s, controls=False, control="joint"):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        probes = s.probe.transpose(1, 2)
        sites = z.sites.reshape(b * k, n, h * d)
        one, extra, tri = z.table
        support = reader.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(support, one, extra, tri, z.ids, s.query)

        def dots_for(keys):
            x = keys.view(b, k * n, h, d).permute(0, 2, 3, 1)
            dots = (probes @ x).view(b, h, p, k, n)
            return dots

        atom = z.prior.view(b, k)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        original = segment.paired.Bias.apply(dots_for(sites), support, d**0.5)
        assignment = atom_assignment.Assignment.apply(original, z.valid, d**-0.5)
        values = self.update.project(s.probe.flatten(2)).view(b, p, h, d)
        values = (values * (s.influence[..., None] * 32).to(values.dtype)).transpose(1, 2)
        delivered = assignment.flatten(3).transpose(2, 3) @ values
        messages = delivered.transpose(1, 2).reshape(b * k, n, h * d)

        dots = dots_for(sites + self.update(sites, messages))
        updated = segment.paired.Bias.apply(dots, support, d**0.5)
        part = atom_partition.Partition.apply
        value = part(updated, z.valid, d**-0.5)
        pot = 2 * torch.sigmoid(dots * d**-0.5)
        stats = atom_events.Events.apply(pot, z.ids, s.query, z.table)
        count = self.events(features(stats, control))
        pooled = (value * s.influence[:, None]).sum(2)
        initial = ion + self.core.response(pooled).squeeze(-1).float() * 8
        field = torch.cat((value, count), -1).to(sites.dtype)
        live = z.valid.view(b, k, n).any(-1)
        return atom, ion, *self.competition(field, s.probe, s.influence, initial, live, controls)


def model():
    return Reader(reader.base.AtomIon())


def make(pin):
    require(pin is None, "train from scratch")
    fit = contest.Fit()
    net = Reader(fit.net.core)
    net.update = fit.net.update
    net.competition = fit.net.competition
    fit.net = net
    fit.optimizer.add_param_group(dict(params=net.events.parameters()))
    return fit


if __name__ == "__main__":
    contest.base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        result = fit.epoch(96)
        result["val"] = fit.validate(64)
    print(
        json.dumps(
            result
            | dict(
                axis=fit.axis,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
