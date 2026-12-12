"""Adapt a pretrained ion model on mutually recoverable positional alternatives."""

import json
import math
import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_triad as triad
from scripts.discovery import atom_triage_issue as rollout
from scripts.discovery import atom_twins_store as twins
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "orbit"
START = "c4609626793ae9c0aa648d5350e2cf0b9e8c3d6a4fc5facb140e3b0b2edcc8f9"
MODULES = (triad, *triad.MODULES, twins, rollout)
CHALLENGE_CONTROLS = ("separate", "count", "omit")
EPOCHS = 16
CHECKS = tuple(range(1, EPOCHS + 1))
BATCH = contest.BATCH
WIDTH = 8


class Reader(triad.Reader):
    def scores(self, z, s, controls=False, control="joint"):
        scores = super().scores(z, s, controls, control)
        valid = z.valid.any(1).view_as(scores[0])
        return tuple(x.masked_fill(~valid, -1.0e6) for x in scores)


def model():
    return Reader(triad.reader.base.AtomIon())


def initialize(net):
    root = issue.directory(triad)
    fit = read_receipt(root / "fit.json", START)
    path = root / "model.pt"
    require(
        fit["binding"] == issue.atom_lab.binding(triad, None) and digest(path) == fit["model"],
        "wrong checkpoint",
    )
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))


class Graph:
    def __init__(self, raw, positions):
        self.raw = raw
        self.positions = torch.as_tensor(positions, dtype=torch.long, device="cuda").flatten()

    def lengths(self, positions):
        return self.raw.lengths(self.positions[positions])

    def gather(self, positions, length):
        g = self.raw.gather(self.positions[positions], length)
        return g, torch.zeros_like(positions, dtype=torch.float32)


class Fit(contest.Fit):
    def __init__(self):
        device = "cuda"
        m, labels = base.menus.fit()
        menu, raw = twins.load(twins.PIN, device=device, k3=True)
        require(
            np.array_equal(m.owners, menu.owners) and np.array_equal(menu.valid, menu.positions >= 0),
            "bad graph addresses",
        )
        sizes = menu.valid.sum(1)
        keep = sizes >= 2
        require(
            np.array_equal(keep, menu.valid[:, 0]) and np.all(~keep | labels.train | labels.validation),
            "bad support",
        )
        self.rows = torch.as_tensor(np.flatnonzero(keep & labels.train), device=device)
        self.val = torch.as_tensor(np.flatnonzero(keep & labels.validation), device=device)
        require(len(self.rows) == 48641 and len(self.val) > 0, "unexpected sample")
        self.axis = dict(
            original=m.identity(),
            start=START,
            twins=twins.PIN,
            positions=sha(menu.positions),
            width=WIDTH,
            training=len(self.rows),
            validation=len(self.val),
        )
        self.width = WIDTH
        self.valid = torch.as_tensor(menu.valid, device=device)
        self.target = torch.zeros(len(keep), dtype=torch.long, device=device)
        self.graph = Graph(raw, menu.positions)
        self.positions = self.rows[:, None] * WIDTH + torch.arange(WIDTH, device=device)
        self.lengths = self.graph.lengths(self.positions.flatten()).view_as(self.positions).amax(1)
        physical = base.scans.load("fit")
        require(np.array_equal(m.owners, physical.owners), "measurement drift")
        self.measurements = contest.atom_strict.Crop(base.quadrature.Quadrature(physical, device))
        del physical
        x = base.fit_projection.load().spectra
        require(np.array_equal(m.owners, x.owners), "projection drift")
        self.fine = base.round_fit.upload([x], x.owners, int(np.diff(x.indptr).max()), device)
        self.net = model()
        initialize(self.net)
        self.net.cuda()
        self.rate = torch.zeros((), device=device)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.025,
            fused=True,
            capturable=True,
        )
        self.ids = torch.empty(BATCH, dtype=torch.long, device=device)
        self.slots = torch.empty((BATCH, WIDTH), dtype=torch.long, device=device)
        self.totals = torch.zeros(7, device=device)
        self.weights = torch.tensor([0.15, 0.35, 1.0, 0.5, 1.0], device=device)
        self.steps = 0
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        total = EPOCHS * math.ceil(len(self.rows) / BATCH)
        t = torch.arange(1, total + 1, device=device) / total
        self.rates = 0.00012 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )


def make(pin):
    require(pin is None, "checkpoint pinned by recipe")
    return Fit()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            rollout.run(NAME, sys.argv[1], scope)
        sys.exit(0)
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
