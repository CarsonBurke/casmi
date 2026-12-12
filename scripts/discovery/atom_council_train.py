"""Bucket whole owner menus. Capture gradient accumulation and optimizer separately."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_council as recipe
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_lab, atom_strict
from scripts.discovery.refit_model_data import digest, require

BATCH = 8
ACCUM = 8
EPOCHS = 24
ROOT = Path("data/tmp/discovery_atom_council_20261212")


def binding():
    return dict(
        net=atom_lab.binding(recipe, None),
        trainer=digest(__file__),
        owners=BATCH,
        accum=ACCUM,
        epochs=EPOCHS,
        width=128,
        patience=4,
    )


class Fit(base.Fit):
    def __init__(self):
        super().__init__()
        self.measurements = atom_strict.Crop(self.measurements)
        self.net = recipe.Reader(self.net)
        self.optimizer.add_param_group(dict(params=self.net.update.parameters()))
        self.optimizer.add_param_group(dict(params=self.net.competition.parameters()))
        self.graph = recipe.inputs(self.graph, "fit")
        self.ids = self.ids[:BATCH]
        self.slots = torch.empty((BATCH, self.width), device="cuda", dtype=torch.long)
        # Full menu loss and forward supervision use the original truth address.
        self.positions = self.rows[:, None] * self.width + torch.arange(self.width, device="cuda")
        self.lengths = self.graph.lengths(self.positions.flatten()).view_as(self.positions).amax(1)
        require(
            self.width == 128
            and len(self.rows) % (BATCH * ACCUM) == 0
            and self.lengths.max() <= base.BUCKETS[-1],
            "unexpected axis",
        )
        self.stream = torch.cuda.Stream()
        total = EPOCHS * len(self.rows) // (BATCH * ACCUM)
        t = torch.arange(1, total + 1, device="cuda") / total
        self.rates = 0.00045 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )
        self.weights = torch.tensor([0.15, 0.35, 1.0, 0.5, 1.0], device="cuda")

    def backward(self, length):
        v = torch.randint(base.quadrature.VIEWS, (BATCH,), device="cuda")
        x = self.measurements.get(self.ids, v)
        g = self.graph.gather(self.slots.flatten(), length)
        valid = self.valid[self.ids]
        target = self.target[self.ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(x)
            score = torch.stack(self.net.scores(z, s)).masked_fill(~valid[None], -1e6)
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
        ((losses * self.weights).sum() / ACCUM).backward()
        self.totals[:5].add_(losses.detach())
        self.totals[6].add_((score[-1].detach().argmax(1) == target).float().mean())

    def update(self):
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=False)
        self.totals[5].add_(norm * ACCUM)

    def replay(self, key, fn):
        if self.steps < ACCUM:
            fn()
            return
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                fn()
            self.graphs[key] = graph
        self.graphs[key].replay()

    def epoch(self, limit=None):
        start = perf_counter()
        rows, positions, widths = base.batches(self.rows, self.positions, self.lengths, BATCH)
        sequence = range(len(rows))
        if limit:
            # Sample all rare kernel shapes and include complete update blocks.
            extra = []
            for L in set(widths):
                extra.extend([i for i, w in enumerate(widths) if w == L][:4])
            prefix = [i for i in range(len(rows)) if i not in extra]
            sequence = prefix[:ACCUM] + extra + prefix[ACCUM : limit - len(extra)]
        self.totals.zero_()
        events = []
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for j in sequence:
                length = widths[j]
                self.ids.copy_(rows[j])
                self.slots.copy_(positions[j])
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                self.replay(length, lambda length=length: self.backward(length))
                if (self.steps + 1) % ACCUM == 0:
                    self.rate.copy_(self.rates[self.steps // ACCUM])
                    self.replay("optimizer", self.update)
                end.record()
                events.append((length, begin, end))
                self.steps += 1
        torch.cuda.current_stream().wait_stream(self.stream)
        totals = (self.totals / len(sequence)).cpu().numpy()
        require(
            np.isfinite(totals).all()
            and int(self.optimizer.state[self.net.start.weight]["step"]) == self.steps // ACCUM,
            "invalid training",
        )
        groups = {L: [] for L in set(widths)}
        for L, a, b in events:
            groups[L].append(a.elapsed_time(b))
        return dict(
            steps=self.steps,
            values=totals.tolist(),
            seconds=perf_counter() - start,
            ms={L: [widths.count(L), len(t), float(np.median(t)), sum(t)] for L, t in groups.items()},
        )


def run(profile):
    spec = binding()
    base.refit_model.configure()
    torch.manual_seed(37883)
    if not profile:
        ROOT.mkdir(exist_ok=False)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Fit()
        best = math.inf
        stats = dict(binding=spec, axis=fit.axis, epochs=[])
        for epoch in range(1, (1 if profile else EPOCHS) + 1):
            result = fit.epoch(96 if profile else None)
            result["val"] = fit.validate(64 if profile else None)
            print(json.dumps(result), flush=True)
            stats["epochs"].append(result)
            loss = result["val"]["values"][-1]
            if loss < best:
                best = loss
                stats["selected"] = epoch
                if not profile:
                    torch.save(fit.net.state_dict(), ROOT / "candidate.pt")
                    (ROOT / "candidate.pt").replace(ROOT / "model.pt")
            if epoch - stats["selected"] >= 4:
                break
        require(spec == binding(), "training drift")
        stats.update(elapsed=perf_counter() - start, reserved=torch.cuda.max_memory_reserved() / 2**30)
    stats.update(scope=scope.report(), process=usage.process())
    if profile:
        print(json.dumps(stats | dict(binding=None, axis=None, epochs=None)))
    else:
        stats["model"] = digest(ROOT / "model.pt")
        with (ROOT / "fit.json").open("x") as f:
            json.dump(stats, f, allow_nan=False, indent=2)
        print(digest(ROOT / "fit.json"), stats["selected"], stats["process"])


if __name__ == "__main__":
    require(sys.argv[1:] in (["profile"], ["train"]), "profile or train")
    run(sys.argv[1] == "profile")
