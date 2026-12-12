"""Update every ion's chemical alternatives from all other ions' bids."""

import json
import sys
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_council as council
from scripts.discovery import atom_triad as triad
from scripts.discovery import atom_triage_issue as rollout

NAME = "cavity"
MODULES = (triad, *triad.MODULES, rollout)
EPOCHS = triad.EPOCHS
CHECKS = triad.CHECKS


def alternatives(score, bids, live):
    other = (score + bids.sum(-1))[..., None] - bids
    return (other * 0.5).masked_fill(~live[..., None], -1.0e6).softmax(1) * live[..., None]


class Competition(council.Competition):
    def forward(self, field, probe, influence, score, live, controls=False):
        b, k, p, c = field.shape
        uniform = live.float() / live.sum(1, keepdim=True).clamp_min(1)
        posterior = (0.5 * score).masked_fill(~live, -1.0e6).softmax(1) * live
        pool = (torch.stack((uniform, posterior), 1) @ field.flatten(2)).view(b, 2, p, c)
        cues = torch.cat((self.channel(probe.flatten(2)), (1 + influence * p).log()), -1).to(field.dtype)

        def bids(broad, narrow):
            x = torch.cat((field, field - broad, field - narrow, cues[:, None].expand(-1, k, -1, -1)), -1)
            return 8 * (self.read(x) * influence[:, None]).sum(-1)

        broad = pool[:, :1]
        initial = bids(broad, pool[:, 1:])
        weights = alternatives(score, initial, live)
        updated = (weights[..., None] * field).sum(1, keepdim=True).to(field.dtype)
        joint = score + bids(broad, updated).sum(-1)
        if controls:
            return (
                joint,
                score + initial.sum(-1),
                score + bids(broad, broad).sum(-1),
                score + bids(field, field).sum(-1),
            )
        return (joint,)


def model():
    net = triad.model()
    net.competition = Competition().to(net.background.device)
    return net


def make(pin):
    fit = triad.make(pin)
    old = fit.net.competition
    comp = Competition()
    comp.channel, comp.read = old.channel, old.read
    fit.net.competition = comp
    return fit


if __name__ == "__main__":
    triad.contest.base.refit_model.configure()
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            rollout.run(NAME, sys.argv[1], scope)
    else:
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
