"""Inference with a learned covariance over ion evidence on the mixed 23-way menu."""

import json
import sys
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import ion_precision
from scripts.discovery import atom_mixedtriad as k3
from scripts.discovery.refit_model_data import require

NAME = "whiten"
MODULES = (k3, *k3.MODULES, ion_precision)
EPOCHS = k3.EPOCHS
CHECKS = k3.CHECKS
CHALLENGE_CONTROLS = k3.CHALLENGE_CONTROLS


def model():
    net = k3.model()
    net.competition = ion_precision.Competition()
    return net


def make(pin):
    fit = k3.make(pin)
    old = list(fit.net.competition.parameters())
    (group,) = [g for g in fit.optimizer.param_groups if g["params"][0] is old[0]]
    require([id(p) for p in group["params"]] == [id(p) for p in old], "mismatched optimizer")
    fit.net.competition = ion_precision.Competition().cuda()
    group["params"] = list(fit.net.competition.parameters())
    require(
        {id(p) for g in fit.optimizer.param_groups for p in g["params"]}
        == {id(p) for p in fit.net.parameters()},
        "incomplete optimizer",
    )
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
