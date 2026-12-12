"""Compete with new molecules selected by a cross-formula search and physical match."""

import json
import math
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_intervene as mixed
from scripts.discovery import guided_fit_offset as offset
from scripts.discovery.refit_model_data import require, sha

NAME = "guided"
store = offset.store
MODULES = (offset, store, mixed, *mixed.MODULES)
EPOCHS = 16
CHECKS = tuple(range(1, EPOCHS + 1))
model = mixed.model
BATCH = mixed.BATCH
WIDTH = mixed.WIDTH
PRIOR = "afa3ddd8357b2196ffb42bdab58edf1aa102e5264455d1656ec9aa79b6d4a275"


class Fit(mixed.contest.Fit):
    def __init__(self, pin):
        receipt = offset.read(pin)
        super().__init__()
        x = store.load(receipt["bank"])
        role, owners, target, position, native = mixed.examples(x)
        prior = offset.load(pin, role, owners, target, position, native)
        held = x.held[owners]
        require(
            sha(held) == receipt["held"]
            and sha(x.family[owners]) == receipt["families"]
            and sha(x.folds[owners]) == receipt["roles"],
            "prior population mismatch",
        )
        self.strata = role
        self.axis = dict(
            base=self.axis,
            bank=receipt["bank"],
            layout=receipt["axis"],
            prior=pin,
            conditional=sha(prior),
            families=receipt["families"],
            train=np.bincount(role[~held], minlength=3).tolist(),
            validation=np.bincount(role[held], minlength=3).tolist(),
        )
        del x

        def gpu(x):
            return torch.as_tensor(x, device="cuda")

        self.rows = gpu(np.flatnonzero(~held))
        self.val = gpu(np.flatnonzero(held))
        self.target = gpu(target)
        self.valid = gpu(position >= 0)
        self.price = gpu(prior)
        self.width = WIDTH
        self.graph = mixed.Mixed(store.append(self.graph.raw, receipt["bank"]), gpu(position), self.price)
        owner = gpu(owners)
        self.measurements = mixed.Mapped(self.measurements, owner)
        self.fine = tuple(mixed.Mapped(a, owner) for a in self.fine)
        self.slots = torch.empty((BATCH, WIDTH), device="cuda", dtype=torch.long)
        self.positions = self.rows[:, None] * WIDTH + torch.arange(WIDTH, device="cuda")
        lengths = self.graph.lengths(self.positions.flatten()).view_as(self.positions)
        require(
            torch.equal(lengths > 0, self.valid[self.rows])
            and lengths.max() <= max(mixed.contest.base.BUCKETS),
            "wrong graph layout",
        )
        self.lengths = lengths.amax(1)
        net = mixed.Reader(self.net.core)
        net.update, net.competition = self.net.update, self.net.competition
        self.net = net
        self.optimizer.add_param_group(dict(params=net.events.parameters()))
        total = mixed.EPOCHS * math.ceil(len(self.rows) / BATCH)
        t = torch.arange(1, total + 1, device="cuda") / total
        self.rates = 0.00045 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )


def make(pin):
    require(pin is None, "fixed guided prior")
    return Fit(PRIOR)


if __name__ == "__main__":
    mixed.contest.base.refit_model.configure()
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
