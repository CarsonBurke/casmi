"""Conditional spectral update to an independent retrieval prefix."""

import json
import math
from time import perf_counter

import numpy as np
import torch

from casmi import metric, usage
from scripts.discovery import atom_contest_data as data
from scripts.discovery import atom_council as council
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_strict
from scripts.discovery.refit_model_data import require

NAME = "contest"
MODULES = (council, *council.MODULES, data)
BATCH = 64
WIDTH = 15
EPOCHS = 24
CHECKS = tuple(range(1, EPOCHS + 1))


def add_prior(z, price):
    require(price.shape == z.prior.shape, "wrong price shape")
    return z._replace(prior=z.prior + price)


class Reader(council.Reader):
    def molecules(self, g):
        graph, price = g
        return add_prior(super().molecules(graph), price)


class Priced:
    """Map logical addresses to the first 15 drawings per owner."""

    def __init__(self, graph, price):
        self.raw = graph
        self.stride = price.shape[1]
        self.price = price[:, :WIDTH].contiguous().flatten()

    def absolute(self, idx):
        return idx // WIDTH * self.stride + idx % WIDTH

    def lengths(self, idx):
        return self.raw.lengths(self.absolute(idx))

    def gather(self, idx, length):
        return self.raw.gather(self.absolute(idx), length), self.price[idx]


def model():
    return Reader(council.reader.base.AtomIon())


def eligible(ids, target):
    y = target[ids]
    return ids[(y >= 0) & (y < WIDTH)]


class Fit(base.Fit):
    def __init__(self):
        super().__init__()
        self.net = Reader(self.net)
        self.optimizer.add_param_group(dict(params=self.net.update.parameters()))
        self.optimizer.add_param_group(dict(params=self.net.competition.parameters()))
        self.measurements = atom_strict.Crop(self.measurements)
        self.rows = eligible(self.rows, self.target)
        self.val = eligible(self.val, self.target)
        self.valid = self.valid[:, :WIDTH]
        self.graph = Priced(council.inputs(self.graph, "fit"), self.price)
        self.width = WIDTH
        self.axis = dict(original=self.axis, width=WIDTH, train=len(self.rows), validation=len(self.val))
        require(
            len(self.rows) == 54319 and self.valid[self.rows].all() and self.valid[self.val].all(),
            "unexpected prefix",
        )
        self.ids = self.ids[:BATCH]
        self.slots = torch.empty((BATCH, WIDTH), device="cuda", dtype=torch.long)
        self.positions = self.rows[:, None] * WIDTH + torch.arange(WIDTH, device="cuda")
        self.lengths = self.graph.lengths(self.positions.flatten()).view_as(self.positions).amax(1)
        self.stream = torch.cuda.Stream()
        total = EPOCHS * math.ceil(len(self.rows) / BATCH)
        t = torch.arange(1, total + 1, device="cuda") / total
        self.rates = 0.00045 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )
        self.weights = torch.tensor([0.15, 0.35, 1.0, 0.5, 1.0], device="cuda")
        targets = self.target[self.val]
        scores = self.price[self.val, :WIDTH]
        answer = scores.gather(1, targets[:, None])
        tol = metric.TIE_RTOL * answer.abs().clamp_min(1.0)
        diff = scores - answer
        self.axis["control_rr"] = float(
            metric.expected_rr(
                (diff > tol).sum(1).cpu().numpy(), (diff.abs() <= tol).sum(1).cpu().numpy() - 1
            ).mean()
        )
        self.axis["control_nll"] = (scores.logsumexp(1) - answer.squeeze(1)).mean().item()

    def step(self, length):
        self.optimizer.zero_grad(set_to_none=True)
        v = torch.randint(base.quadrature.VIEWS, (BATCH,), device="cuda")
        x = self.measurements.get(self.ids, v)
        g = self.graph.gather(self.slots.flatten(), length)
        target = self.target[self.ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(x)
            score = torch.stack(self.net.scores(z, s))
            labels = target[None, :, None].expand(3, -1, 1)
            choices = (score.logsumexp(-1) - score.gather(2, labels).squeeze(2)).mean(1)
            true = z.vector[torch.arange(BATCH, device="cuda") * self.width + target]
            sim = (s.vector @ true.T).float() * 32
            pair = ((sim.logsumexp(0) + sim.logsumexp(1)) * 0.5 - sim.diagonal()).mean()
            index = self.fine[0][self.ids].long()
            w = self.fine[1][self.ids].float().masked_fill(index >= 49152, 0.0)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            decoded = self.net.decode(50 * true).float() + self.net.background
            fine = -(decoded.log_softmax(1).gather(1, index.clamp_max(49151)) * w).sum(1).mean()
            losses = torch.cat((choices, torch.stack((pair, fine))))
        (losses * self.weights).sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(norm)
        self.totals[6].add_((score[-1].detach().argmax(1) == target).float().mean())

    def epoch(self, limit=None):
        begin = perf_counter()
        missing = (-len(self.rows)) % BATCH
        more = torch.randperm(len(self.rows), device="cuda")[:missing]
        idx = torch.cat((torch.arange(len(self.rows), device="cuda"), more))
        rows, positions, widths = base.batches(self.rows[idx], self.positions[idx], self.lengths[idx], BATCH)
        self.totals.zero_()
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        events = []
        sequence = range(len(rows))
        if limit:
            # Include the true high-water batches in the profile.
            sequence = sorted(set(range(limit)) | {widths.index(L) for L in set(widths)})
        with torch.cuda.stream(stream):
            for j in sequence:
                L = widths[j]
                self.ids.copy_(rows[j])
                self.slots.copy_(positions[j])
                self.rate.copy_(self.rates[self.steps])
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                if self.steps < 4:
                    self.step(L)
                else:
                    if L not in self.graphs:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                            self.step(L)
                        self.graphs[L] = graph
                    self.graphs[L].replay()
                end.record()
                events.append((L, start, end))
                self.steps += 1
        torch.cuda.current_stream().wait_stream(stream)
        totals = (self.totals / len(sequence)).cpu().numpy()
        require(
            np.isfinite(totals).all()
            and int(self.optimizer.state[self.net.start.weight]["step"]) == self.steps,
            "invalid training step",
        )
        timings = {L: [a.elapsed_time(b) for width, a, b in events if width == L] for L in set(widths)}
        return dict(
            steps=self.steps,
            values=totals.tolist(),
            seconds=perf_counter() - begin,
            ms={L: [widths.count(L), len(t), float(np.median(t)), sum(t)] for L, t in timings.items()},
        )


def make(pin):
    require(pin is None, "train from scratch")
    return Fit()


if __name__ == "__main__":
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Fit()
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
