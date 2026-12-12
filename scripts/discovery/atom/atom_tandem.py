"""Learn a full spectral decision and the evidence remaining after a strong expert."""

import json
import sys
from time import perf_counter

import torch
from torch import nn

from casmi import usage
from scripts.discovery import atom_apprentice as first
from scripts.discovery.refit_model_data import require, sha

k3 = first.k3
NAME = "tandem"
MODULES = (first, *first.MODULES)
EPOCHS = 15
CHECKS = tuple(range(1, EPOCHS + 1))
CHALLENGE_CONTROLS = k3.CHALLENGE_CONTROLS


class Competition(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Linear(128, 4, bias=False)
        self.read = nn.Sequential(
            nn.Linear(32, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 8, bias=False)
        )
        with torch.no_grad():
            self.read[-1].weight.mul_(0.15)

    def forward(self, field, probe, influence, score, live, controls=False):
        b, k, p, c = field.shape
        uniform = live.float() / live.sum(1, keepdim=True).clamp_min(1)
        posterior = (0.5 * score).masked_fill(~live, -1e6).softmax(1) * live
        pool = (torch.stack((uniform, posterior), 1) @ field.flatten(2)).view(b, 2, p, c)
        cues = torch.cat((self.channel(probe.flatten(2)), (1 + influence * p).log()), -1).to(field.dtype)

        def read(broad, narrow):
            x = torch.cat((field, field - broad, field - narrow, cues[:, None].expand(-1, k, -1, -1)), -1)
            bid = self.read(x).unflatten(-1, (2, 4))
            return (8 * (bid * influence[:, None, :, None]).sum((2, 4))).unbind(-1)

        absolute, delta = read(pool[:, :1], pool[:, 1:])
        values = score + absolute, delta
        if not controls:
            return values
        return *values, read(pool[:, :1], pool[:, :1])[1], read(field, field)[1]


class Dual:
    def __init__(self, graph, expert):
        self.graph = graph
        self.lengths = graph.lengths
        self.expert = expert.flatten()

    def gather(self, slots, width):
        g, price = self.graph.gather(slots, width)
        return g, (price, self.expert[slots])


def outputs(raw, teacher, live):
    graph, _, full, delta, *controls = raw
    values = (graph, full, teacher + delta)
    if controls:
        values = (*values, teacher, *(teacher + x for x in controls))
    return tuple(s.masked_fill(~live, -1.0e6) for s in values)


class Reader(k3.triad.Reader):
    def molecules(self, g):
        graph, prices = g
        native, expert = prices if isinstance(prices, tuple) else (prices, None)
        z = super().molecules((graph, native))
        return z._replace(table=(z.table, expert, z.prior - native))

    def scores(self, z, s, controls=False, control="joint"):
        table, expert, graph = z.table
        raw = super().scores(z._replace(table=table), s, controls, control)
        teacher = (z.prior - graph if expert is None else expert).view_as(raw[0])
        return outputs(raw, teacher, z.valid.any(1).view_as(teacher))


def model():
    net = Reader(k3.triad.reader.base.AtomIon())
    net.competition = Competition()
    return net


def make(pin):
    fit = k3.make(pin)
    owner = fit.measurements.owners.cpu().numpy()
    bank = first.read.mixed.bank.load(first.read.mixed.PIN)
    axis = {k: fit.axis[k] for k in (*k3.priced.offset.AXIS, "conditional")}
    scores = first.read.read(first.PINS, axis, owner, bank.family, bank.held[owner], fit.valid.cpu().numpy())
    fit.price = torch.as_tensor(scores[0], device="cuda")
    fit.axis.update(teacher=list(first.PINS), posterior=sha(scores[0]))
    fit.graph = Dual(fit.graph, fit.price)
    old = fit.net
    net = Reader(old.core)
    net.update, net.events = old.update, old.events
    net.competition = Competition().cuda()
    (group,) = [g for g in fit.optimizer.param_groups if g["params"][0] is old.competition.channel.weight]
    group["params"] = list(net.competition.parameters())
    require(
        {id(p) for g in fit.optimizer.param_groups for p in g["params"]} == {id(p) for p in net.parameters()},
        "missed parameters",
    )
    fit.net = net
    fit.weights[1] = 1.0
    return fit


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            k3.rollout.run(NAME, sys.argv[1], scope)
    else:
        k3.triad.contest.base.refit_model.configure()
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
                    elapsed=perf_counter() - start,
                    scope=scope.report(),
                    process=usage.process(),
                    reserved=torch.cuda.max_memory_reserved() / 2**30,
                )
            )
        )
