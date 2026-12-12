"""One K2 ion model over native and generated alternatives under blind deletions."""

import json
import math
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_events as events
from scripts.discovery import rival_mask_store as bank
from scripts.discovery.refit_model_data import require, sha

NAME = "intervene"
PIN = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"
MODULES = (events, *events.MODULES, bank, bank.geometry, bank.blind)
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS
WIDTH = bank.WIDTH
BATCH = contest.BATCH


def prepare(view, y, keep):
    ids = np.flatnonzero(keep & (y < WIDTH))
    valid = view.valid[ids]
    target = y[ids]
    require(valid[np.arange(len(ids)), target].all(), "nonpayable")
    price = view.native[ids].astype(np.float32)
    require(np.isfinite(price[valid]).all(), "invalid OOF price")
    price -= np.where(valid, price, -np.inf).max(1, keepdims=True)
    return ids, target, np.where(valid, view.position[ids], -1), np.where(valid, price, 0.0)


def examples(x):
    n = len(x.owners)
    intact = x.target()
    live = intact < 15
    forced = np.where(live, intact + 1, 0)
    h = np.arange(n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    h = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
    h ^= h >> 31
    random = 1 + ((h >> 3) % 15).astype(np.int64)
    parts = [
        prepare(x.view(), intact, np.ones(n, bool)),
        prepare(x.view(forced), x.target(forced), live),
        prepare(x.view(random), x.target(random), ((h % 8) == 0) & (random != forced)),
    ]
    require((parts[1][1] >= 15).all(), "withdrawn DB survived")
    role = np.repeat(np.arange(3), [len(p[0]) for p in parts])
    return role, *(np.concatenate(column) for column in zip(*parts, strict=True))


class Mapped:
    def __init__(self, raw, owners):
        self.raw = raw
        self.owners = owners

    def __getitem__(self, ids):
        return self.raw[self.owners[ids]]

    def get(self, ids, view):
        return self.raw.get(self.owners[ids], view)


class Mixed:
    def __init__(self, raw, positions, price):
        self.raw = raw
        self.position = positions.flatten()
        self.price = price.flatten()

    def lengths(self, slots):
        return self.raw.lengths(self.position[slots])

    def gather(self, slots, length):
        return self.raw.gather(self.position[slots], length), self.price[slots]


class Reader(events.Reader):
    def scores(self, z, s, controls=False, control="joint"):
        result = super().scores(z, s, controls, control)
        live = z.valid.any(1).view_as(result[0])
        return tuple(r.masked_fill(~live, -1.0e6) for r in result)


def model():
    return Reader(events.reader.base.AtomIon())


class Fit(contest.Fit):
    def __init__(self):
        super().__init__()
        x = bank.load(PIN)
        role, owners, target, position, price = examples(x)
        held = x.held[owners]
        self.strata = role
        self.axis = dict(
            base=self.axis,
            bank=PIN,
            owners=sha(owners),
            target=sha(target),
            position=sha(position),
            price=sha(price),
            train=np.bincount(role[~held], minlength=3).tolist(),
            validation=np.bincount(role[held], minlength=3).tolist(),
        )

        def gpu(v):
            return torch.as_tensor(v, device="cuda")

        self.rows = gpu(np.flatnonzero(~held))
        self.val = gpu(np.flatnonzero(held))
        self.target = gpu(target)
        self.valid = gpu(position >= 0)
        self.price = gpu(price)
        self.width = WIDTH
        self.graph = Mixed(bank.append(self.graph.raw, PIN), gpu(position), self.price)
        owner = gpu(owners)
        self.measurements = Mapped(self.measurements, owner)
        self.fine = tuple(Mapped(a, owner) for a in self.fine)
        self.slots = torch.empty((BATCH, WIDTH), device="cuda", dtype=torch.long)
        self.positions = self.rows[:, None] * WIDTH + torch.arange(WIDTH, device="cuda")
        self.lengths = self.graph.lengths(self.positions.flatten()).view_as(self.positions).amax(1)
        require(int(self.lengths.max()) <= max(contest.base.BUCKETS), "long training graph")
        net = Reader(self.net.core)
        net.update, net.competition = self.net.update, self.net.competition
        self.net = net
        self.optimizer.add_param_group(dict(params=net.events.parameters()))
        total = EPOCHS * math.ceil(len(self.rows) / BATCH)
        t = torch.arange(1, total + 1, device="cuda") / total
        self.rates = 0.00045 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )


def make(pin):
    require(pin is None, "bank pinned by recipe")
    return Fit()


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
