"""Condition K3 competition on a strong cross-fitted K2 reader."""

import json
import sys
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_mixedtriad as k3
from scripts.discovery import residual_read as read
from scripts.discovery.refit_model_data import require, sha

NAME = "apprentice"
MODULES = (k3, *k3.MODULES, read, read.teacher)
EPOCHS = k3.EPOCHS
CHECKS = k3.CHECKS
CHALLENGE_CONTROLS = k3.CHALLENGE_CONTROLS
model = k3.model
PINS = (
    "6e52e0be6c9f06c37c3b94f8a2d707246a12037d356c567ece0e24bf262e1777",
    "2a2c7839aeceefbe85be0d71671254c2bdc5689e6a157914cc203afddae0b0d5",
)


def make(pin):
    fit = k3.make(pin)
    owner = fit.measurements.owners.cpu().numpy()
    bank = read.mixed.bank.load(read.mixed.PIN)
    axis = {k: fit.axis[k] for k in (*k3.priced.offset.AXIS, "conditional")}
    scores = read.read(PINS, axis, owner, bank.family, bank.held[owner], fit.valid.cpu().numpy())
    fit.price.copy_(torch.from_numpy(scores[0]))
    require(fit.price.data_ptr() == fit.graph.price.data_ptr(), "detached teacher")
    fit.axis.update(teacher=list(PINS), posterior=sha(scores[0]))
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
