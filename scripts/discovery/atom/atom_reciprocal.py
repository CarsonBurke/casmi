"""Uniform independent identification inside complete measured-isomer blocks."""

import json
import math
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_events as events
from scripts.discovery import atom_ion_train as base
from scripts.discovery.refit_model_data import require

NAME = "reciprocal"
MODULES = (events, *events.MODULES)
WIDTH = 8
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS
BATCH = contest.BATCH


def blocks(order, formula, slot):
    """A shuffled formula's consecutive elements go to different blocks in turn."""
    rows = order[formula[order].argsort(stable=True)]
    sizes = torch.unique_consecutive(formula[rows], return_counts=True)[1]
    count = sizes.repeat_interleave(sizes, output_size=len(rows))
    first = (sizes.cumsum(0) - sizes).repeat_interleave(sizes, output_size=len(rows))
    local = torch.arange(len(rows), device=rows.device) - first
    stride = (count + WIDTH - 1) // WIDTH
    offset = local[:, None] % stride[:, None] + stride[:, None] * torch.arange(WIDTH, device=rows.device)
    other = rows[first[:, None] + offset.clamp_max(count[:, None] - 1)]
    positions = slot[other].masked_fill(offset >= count[:, None], -1)
    keep = count > 1
    return rows[keep], positions[keep], (local // stride)[keep]


class Reader(events.Reader):
    def scores(self, z, s, controls=False, control="joint"):
        scores = super().scores(z, s, controls, control)
        live = z.valid.any(1).view_as(scores[0])
        return tuple(x.masked_fill(~live, -1.0e6) for x in scores)


def model():
    return Reader(events.reader.base.AtomIon())


class Graph:
    def __init__(self, raw, validation):
        self.raw = raw
        self.mapping = validation

    def lengths(self, index):
        return self.raw.lengths(self.mapping[index])

    def gather(self, index, length):
        positions = self.mapping[index]
        return self.raw.gather(positions, length), torch.zeros_like(index, dtype=torch.float32)


class Fit(contest.Fit):
    def __init__(self):
        base.Fit.__init__(self)
        self.net = Reader(self.net)
        for layer in (self.net.update, self.net.competition, self.net.events):
            self.optimizer.add_param_group(dict(params=layer.parameters()))
        self.measurements = contest.atom_strict.Crop(self.measurements)
        self.slot = torch.arange(len(self.target), device="cuda") * self.width + self.target
        self.formula = self.groups.flatten()[self.slot.clamp_min(0)]
        self.train_rows = self.rows
        self.val, pos, label = blocks(self.val, self.formula, self.slot)
        self.target = torch.full_like(self.target, -1)
        self.target[self.val] = label
        self.width = WIDTH
        self.valid = torch.zeros((len(self.target), WIDTH), dtype=torch.bool, device="cuda")
        self.valid[self.val] = pos >= 0
        mapping = torch.full_like(self.valid, -1, dtype=torch.long)
        mapping[self.val] = pos
        self.graph = Graph(contest.council.inputs(self.graph, "fit"), mapping.flatten())
        self.ids = self.ids[:BATCH]
        self.slots = torch.empty((BATCH, WIDTH), device="cuda", dtype=torch.long)
        self.stream = torch.cuda.Stream()
        self.axis = dict(original=self.axis, training=52061, validation=len(self.val), width=WIDTH)
        require(len(self.val) == 1804, "changed validation")
        steps = EPOCHS * math.ceil(52061 / BATCH)
        t = torch.arange(1, steps + 1, device="cuda") / steps
        self.rates = 0.00045 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )
        self.weights = torch.tensor([0.15, 0.35, 1.0, 0.5, 1.0], device="cuda")

    def epoch(self, limit=None):
        order = self.train_rows[torch.randperm(len(self.train_rows), device="cuda")]
        self.rows, self.positions, label = blocks(order, self.formula, self.slot)
        require(len(self.rows) == 52061, "changed groups")
        self.target[self.rows] = label
        self.graph.mapping.view(-1, WIDTH)[self.rows] = self.positions
        self.positions = self.rows[:, None] * WIDTH + torch.arange(WIDTH, device="cuda")
        self.lengths = self.graph.lengths(self.positions.flatten()).view_as(self.positions).amax(1)
        return super().epoch(limit)


def make(pin):
    require(pin is None, "no initialization")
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
