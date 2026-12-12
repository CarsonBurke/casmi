"""Candidate-specific recurrent peak-to-site assignments."""

import json
from time import perf_counter

import torch
from torch import nn

from casmi import usage
from casmi.inverse import atom_assignment
from scripts.discovery import atom_endpoint as reader
from scripts.discovery.refit_model_data import require

NAME = "recurrence"
MODULES = (reader, *reader.MODULES, atom_assignment)
CONTROLS = dict(atom="removed", ion="average", joint="shift")


def inputs(table, role):
    return reader.Inputs(table, reader.bridges.load(role, reader.bridges.PINS[role]))


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(128, 128, bias=False)
        self.interaction = nn.Sequential(
            reader.base.Norm(256), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 128, bias=False)
        )
        with torch.no_grad():
            self.interaction[-1].weight.mul_(0.35)

    def forward(self, sites, messages):
        # Keep message magnitude relative to the initial key. Independent normalization
        # would confuse a site that receives almost nothing with a frequently used one.
        return self.interaction(torch.cat((sites, messages), -1))


class Reader(reader.Reader):
    def __init__(self, net):
        super().__init__(net)
        self.update = Update().to(net.background.device)

    def scores(self, z, s, controls=False):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        probes = s.probe.transpose(1, 2)
        sites = z.sites.reshape(b * k, n, h * d)
        support = reader.physics.marks(z.table, z.ids, s.query, n)

        def logits(keys):
            x = keys.view(b, k * n, h, d).permute(0, 2, 3, 1)
            dots = (probes @ x).view(b, h, p, k, n)
            return reader.physics.Bias.apply(dots, support, d**0.5)

        atom = z.prior.view(b, k)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        def read(dots):
            evidence = reader.base.atom_reduce.evidence(dots, z.valid, s.influence, scale=d**-0.5)
            return ion + self.core.response(evidence).squeeze(-1).float() * 8

        original = logits(sites)
        assignment = atom_assignment.Assignment.apply(original, z.valid, d**-0.5)
        values = self.update.project(s.probe.flatten(2)).view(b, p, h, d)
        values = (values * (s.influence[..., None] * 32).to(values.dtype)).transpose(1, 2)
        delivered = assignment.flatten(3).transpose(2, 3) @ values
        messages = delivered.transpose(1, 2).reshape(b * k, n, h * d)

        def revise(msg):
            return read(logits(sites + self.update(sites, msg)))

        full = revise(messages)
        if controls:
            count = z.valid.sum(1).clamp_min(1)
            mean = (messages.sum(1, keepdim=True) / count[:, None, None]).to(messages.dtype)
            src = (torch.arange(n, device=count.device) + 1) % count[:, None]
            shifted = messages.gather(1, src[..., None].expand_as(messages))
            return atom, ion, full, read(original), revise(mean.expand_as(messages)), revise(shifted)
        return atom, ion, full


def model():
    return Reader(reader.base.AtomIon())


def make(pin):
    require(pin is None, "no pretrained state")
    fit = reader.atom_strict.make(None)
    fit.net = Reader(fit.net)
    fit.optimizer.add_param_group(dict(params=fit.net.update.parameters()))
    fit.graph = inputs(fit.graph, "fit")
    return fit


if __name__ == "__main__":
    from scripts.discovery import atom_ion_train as trainer

    trainer.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        result = fit.epoch(64)
        result["val"] = fit.validate(64)
    result.update(
        elapsed=perf_counter() - start,
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(json.dumps(result))
