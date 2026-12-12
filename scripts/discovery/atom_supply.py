"""Train a production-only reader on signed catalogue and supplementary measurements."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from scripts.discovery import (
    atom_deployment_graphs,
    atom_deployment_release,
    atom_lab,
    atom_measurement_deployment_release,
    atom_race,
    atom_strict,
)
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_measurement_deployment as extra
from scripts.discovery import atom_menu_deployment as supplement
from scripts.discovery.refit_model_data import digest, require

NAME = "supply"
MODULES = (
    supplement,
    extra,
    atom_deployment_graphs,
    atom_deployment_release,
    atom_measurement_deployment_release,
    atom_strict,
    *atom_strict.MODULES,
)
model = base.model.AtomIon
ROOT = Path("data/tmp/discovery_atom_supply_20261212")
WIDTHS = (*base.BUCKETS, 128)


def combine(left, right):
    """Append scan and peak address spaces independently, shift only the new table."""
    x, y = left.x, right.x
    fields = ("mz", "intensity", "pmz", "charge", "adduct", "ce")
    both = {k: torch.cat([getattr(x, k), getattr(y, k)]) for k in fields}
    both["owner_offsets"] = torch.cat((x.owner_offsets, y.owner_offsets[1:] + len(x.pmz)))
    right.table[..., 0].add_(len(x.mz))
    right.table[..., 1].add_(len(x.pmz))
    left.table = torch.cat([left.table, right.table])
    left.x = SimpleNamespace(**both)
    return left


def schedule(rows, lengths):
    """Keep each owner in exactly one batch, then complete the tail from earlier batches."""
    n = len(rows)
    bucket = torch.bucketize(lengths, torch.tensor(WIDTHS, device=rows.device))
    rand = torch.randperm(n, device=rows.device)
    rem = n % base.BATCH
    if rem:
        # Place the extra occurrences in a separate final batch before shuffling batches.
        tail = rand[: base.BATCH]
        rand = rand[rem:]
    order = rand[bucket[rand].argsort(stable=True)]
    if rem:
        order = torch.cat((order, tail))
    order = order.view(-1, base.BATCH)
    order = order[torch.randperm(len(order), device=rows.device)]
    return order, [WIDTHS[j] for j in bucket[order].amax(1).tolist()]


class Supply(base.Fit):
    step = atom_race.Race.step

    def __init__(self):
        super().__init__()
        device = "cuda"
        menu, y = supplement.load()
        self.axis = dict(fit=self.axis, b4=menu.identity())
        self.graph = supplement.graphs(menu, fit=self.graph)
        raw, x = extra.load()
        require(
            np.array_equal(raw.owners, menu.owners) and np.array_equal(x.owners, menu.owners), "mixed axes"
        )
        self.measurements = atom_strict.Crop(
            combine(self.measurements, base.quadrature.Quadrature(raw, device))
        )
        del raw
        fine = base.round_fit.upload([x], x.owners, 629, device)
        self.fine = tuple(
            torch.cat((F.pad(a, (0, b.size(1) - a.size(1))), b)) for a, b in zip(self.fine, fine, strict=True)
        )
        del x, fine
        self.width = 129
        self.rows = torch.cat(
            (self.rows, self.val, len(self.target) + torch.arange(len(y.target), device=device))
        )
        self.target = torch.cat((self.target, torch.tensor(y.target, dtype=torch.long, device=device)))
        self.valid = torch.cat((F.pad(self.valid, (0, 1)), torch.tensor(menu.valid, device=device)))
        prices = torch.cat((F.pad(self.price, (0, 1)), torch.tensor(menu.price, device=device)))
        self.weights_by_slot = atom_race.rates(prices, self.valid)
        forced = torch.tensor(y.forced, device=device)
        self.weights_by_slot[-len(forced) :][forced] = self.valid[-len(forced) :][forced].float()
        self.offset = torch.zeros_like(prices)
        del self.price, self.groups, self.val
        require(
            len(self.rows) == 136622 and self.valid[self.rows, self.target[self.rows]].all().item(),
            "missing positives",
        )
        total = base.EPOCHS * math.ceil(len(self.rows) / base.BATCH)
        t = torch.arange(1, total + 1, device=device) / total
        self.rates = 0.0006 * torch.where(
            t < 0.06, t / 0.06, 0.55 + 0.45 * torch.cos((t - 0.06) * math.pi / 0.94)
        )
        self.stream = torch.cuda.Stream()

    def epoch(self, limit=None):
        begin = perf_counter()
        rows = self.rows
        truth = self.target[rows]
        mask, adj = atom_race.race(self.weights_by_slot[rows], truth)
        self.offset[rows] = adj
        available = mask.to(torch.int32)
        available.scatter_(1, truth[:, None], 2)
        live, choices = available.topk(base.K)
        slots = (rows[:, None] * self.width + choices).masked_fill(live == 0, -1)
        lengths = self.graph.lengths(slots.flatten()).view_as(slots).amax(1)
        order, widths = schedule(rows, lengths)
        rows, positions = rows[order], slots[order]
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


def run(profile):
    # The regular launcher imports this module by its canonical name for issuance.
    from scripts.discovery import atom_supply as recipe

    spec = atom_lab.binding(recipe, None)
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Supply()
        torch.cuda.synchronize()
        stats = dict(
            binding=spec,
            axis=fit.axis,
            load_s=perf_counter() - start,
            epochs=[],
            deployment_only=True,
            allow_promotion=False,
            allow_evaluation=False,
        )
        for _ in range(1 if profile else base.EPOCHS):
            result = fit.epoch(64 if profile else None)
            print(json.dumps(result), flush=True)
            stats["epochs"].append(result)
        require(atom_lab.binding(recipe, None) == spec, "source drift")
        stats.update(
            elapsed=perf_counter() - start,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
        )
    stats.update(process=usage.process(), scope=scope.report())
    if profile:
        print(json.dumps(stats))
    else:
        ROOT.mkdir(parents=True, exist_ok=False)
        torch.save(fit.net.state_dict(), ROOT / "model.pt")
        stats.update(model=digest(ROOT / "model.pt"), selected=base.EPOCHS)
        with (ROOT / "fit.json").open("x") as f:
            json.dump(stats, f, allow_nan=False, indent=2)
        print(digest(ROOT / "fit.json"), stats["process"])


if __name__ == "__main__":
    require(sys.argv[1:] in (["profile"], ["train"]), "expected profile or train")
    run(sys.argv[1] == "profile")
