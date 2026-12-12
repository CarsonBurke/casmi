"""Full three-cut competition on conditional mixed retrieval and edit menus."""

import json
import sys
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_repriced as priced
from scripts.discovery import atom_triad as triad
from scripts.discovery import atom_triage_issue as rollout
from scripts.discovery import rival_three
from scripts.discovery.refit_model_data import require

NAME = "mixedtriad"
MODULES = (priced, *priced.MODULES, triad, *triad.MODULES, rival_three, rollout)
EPOCHS = priced.EPOCHS
CHECKS = priced.CHECKS
CHALLENGE_CONTROLS = triad.CHALLENGE_CONTROLS


class Reader(triad.Reader):
    def scores(self, z, s, controls=False, control="joint"):
        result = super().scores(z, s, controls, control)
        live = z.valid.any(1).view_as(result[0])
        return tuple(r.masked_fill(~live, -1.0e6) for r in result)


def model():
    return Reader(triad.reader.base.AtomIon())


def make(pin):
    fit = priced.make(pin)
    rival_three.attach(fit.graph.raw, rival_three.PIN)
    fit.axis["three"] = rival_three.PIN
    old = fit.net
    net = Reader(old.core)
    net.update, net.competition = old.update, old.competition
    group = fit.optimizer.param_groups[-1]
    require(
        [id(p) for p in group["params"]] == [id(p) for p in old.events.parameters()],
        "unexpected optimizer layout",
    )
    group["params"] = list(net.events.parameters())
    require(
        {id(p) for g in fit.optimizer.param_groups for p in g["params"]} == {id(p) for p in net.parameters()},
        "missed parameter",
    )
    fit.net = net
    return fit


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            rollout.run(NAME, sys.argv[1], scope)
    else:
        triad.contest.base.refit_model.configure()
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
