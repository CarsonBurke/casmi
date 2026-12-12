"""Train the joint spectrum and atom encoders on signed FIT competitors."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import metric, usage
from casmi.inverse import atom_ion as model
from casmi.inverse import atom_quadrature as quadrature
from scripts.discovery import atom_context_store as graphs
from scripts.discovery import atom_measurement_release as scans
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import fit_projection, ion_decoder, refit_model, round_fit
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_atom_ion_20261212")
BATCH = 128
K = 8
EPOCHS = 24
BUCKETS = (24, 32, 48, 64, 96, 112)


def binding():
    return dict(
        code={
            m.__name__: digest(m.__file__)
            for m in (
                model,
                model.atom_fields,
                model.atom_links,
                model.atom_reduce,
                metric,
                quadrature,
                graphs,
                scans,
                menus,
                fit_projection,
                ion_decoder,
                round_fit,
            )
        },
        trainer=digest(__file__),
        spectra=scans.PINS,
        graphs=graphs.PINS,
        menu=menus.MENU,
        labels=menus.TARGET,
        projection=fit_projection.RECEIPT_SHA,
        batch=BATCH,
        alternatives=K,
        epochs=EPOCHS,
        promotion=False,
    )


def draw(rows, targets, price, groups, valid, k=K):
    """Three hard rivals and randomized coverage, favoring formula matches."""
    mask = valid[rows].clone()
    answer = targets[rows, None]
    mask.scatter_(1, answer, False)
    same = groups[rows] == groups[rows].gather(1, answer)
    score = price[rows].masked_fill(~mask, -torch.inf)
    hard = score.topk(3, dim=1).indices
    mask.scatter_(1, hard, False)
    noise = -torch.empty_like(score).exponential_().log()
    other = (noise + same.float() * 1.5).masked_fill(~mask, -torch.inf).topk(k - 4, dim=1).indices
    slots = torch.cat((answer, hard, other), 1)
    keep = torch.cat(
        (torch.ones_like(answer, dtype=torch.bool), score.gather(1, hard).isfinite(), mask.gather(1, other)),
        1,
    )
    return (rows[:, None] * valid.shape[1] + slots).masked_fill(~keep, -1)


def batches(rows, slots, lengths, batch_size):
    """Bucket similar lengths, then randomize batch order before each pass."""
    n = len(rows)
    require(n % batch_size == 0, "incomplete training batch")
    bucket = torch.bucketize(lengths, torch.tensor(BUCKETS, device=rows.device))
    shuffle = torch.randperm(n, device=rows.device)
    by_length = shuffle[torch.argsort(bucket[shuffle], stable=True)].view(-1, batch_size)
    order = by_length[torch.randperm(len(by_length), device=rows.device)]
    widths = bucket[order[:, -1]].tolist()
    return rows[order], slots[order], [BUCKETS[i] for i in widths]


class Fit:
    def __init__(self):
        device = "cuda"
        menu, labels = menus.fit()
        self.axis = menu.identity()
        physical = scans.load("fit")
        require(np.array_equal(menu.owners, physical.owners), "changed scan owners")
        self.measurements = quadrature.Quadrature(physical, device)
        del physical
        x = fit_projection.load().spectra
        require(np.array_equal(menu.owners, x.owners), "changed ion target owners")
        self.fine = round_fit.upload([x], x.owners, int(np.diff(x.indptr).max()), device)
        # Estimate the marginal only on the actual 61,952 training molecules.
        selected = np.flatnonzero(labels.train)
        counts = np.diff(x.indptr)
        mask = np.repeat(labels.train, counts)
        prior = ion_decoder.marginal(
            np.r_[0, np.cumsum(counts[selected])], x.indices[mask], x.values[mask], 49152
        )
        del x, mask
        self.graph = graphs.load("fit", graphs.PINS["fit"], menu)
        self.price, self.groups, self.valid, self.target, self.rows, self.val = (
            torch.tensor(a, device=device)
            for a in (
                menu.price,
                menu.groups,
                menu.valid,
                labels.target,
                selected,
                np.flatnonzero(labels.validation),
            )
        )
        self.width = menu.valid.shape[1]
        self.net = model.AtomIon().cuda()
        self.net.background.copy_(torch.from_numpy(prior))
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
        self.slots = torch.empty((BATCH, K), dtype=torch.long, device=device)
        self.totals = torch.zeros(7, device=device)
        self.weights = torch.tensor([0.25, 0.5, 1.0, 1.0, 1.0], device=device)
        self.steps = 0
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        total = EPOCHS * len(selected) // BATCH
        t = torch.arange(1, total + 1, device=device) / total
        self.rates = 0.0006 * torch.where(
            t < 0.06, t / 0.06, 0.55 + 0.45 * torch.cos((t - 0.06) * math.pi / 0.94)
        )

    def step(self, L):
        self.optimizer.zero_grad(set_to_none=True)
        v = torch.randint(quadrature.VIEWS, (BATCH,), device="cuda")
        x = self.measurements.get(self.ids, v)
        g = self.graph.gather(self.slots.flatten(), L)
        valid = self.slots >= 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(x)
            scores = self.net.scores(z, s)
            losses = model.objectives(
                self.net,
                z,
                s,
                scores,
                valid,
                valid[:, 0],
                self.fine[0][self.ids].long(),
                self.fine[1][self.ids],
            )
        (losses * self.weights).sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(norm)
        self.totals[6].add_(
            (scores[-1].detach().masked_fill(~valid, -torch.inf).argmax(1) == 0).float().mean()
        )

    def epoch(self, limit=None):
        begin = perf_counter()
        slots = draw(self.rows, self.target, self.price, self.groups, self.valid)
        lengths = self.graph.lengths(slots.flatten()).view_as(slots).amax(1)
        rows, positions, widths = batches(self.rows, slots, lengths, BATCH)
        self.totals.zero_()
        stream = torch.cuda.Stream()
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

    @torch.no_grad()
    def validate(self, limit=None):
        start = perf_counter()
        ids = self.val
        positions = ids[:, None] * self.width + torch.arange(self.width, device="cuda")
        lengths = self.graph.lengths(positions.flatten()).view_as(positions).amax(1)
        order = lengths.argsort()
        ids = ids[order]
        positions = positions[order]
        sizes = torch.bucketize(lengths[order], torch.tensor(BUCKETS, device="cuda")).tolist()
        values = []
        for i in range(0, len(ids), 8):
            if limit and i >= limit and i < len(ids) - 16:
                continue
            q = ids[i : i + 8]
            g = self.graph.gather(positions[i : i + 8].flatten(), BUCKETS[sizes[i + len(q) - 1]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.net.molecules(g)
                s = self.net.measurements(self.measurements.get(q, 0))
                logits = torch.stack(self.net.scores(z, s)).masked_fill(~self.valid[q], -torch.inf)
            index = self.target[q][None, :, None].expand(3, -1, 1)
            scores = logits.gather(2, index)
            diff = logits - scores
            tol = metric.TIE_RTOL * scores.abs().clamp_min(1.0)
            better = (diff > tol).sum(2)
            tied = (diff.abs() <= tol).sum(2) - 1
            nll = logits.logsumexp(2) - scores.squeeze(2)
            values.append(torch.stack((better, tied, nll)))
        out = torch.cat(values, 2).cpu().numpy()
        rr = metric.expected_rr(out[0].astype(int), out[1].astype(int))
        avg = np.concatenate((rr, out[2])).mean(1)
        require(np.isfinite(avg).all(), "invalid validation")
        return dict(owners=out.shape[2], values=avg.tolist(), seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("profile", "fit"))
    args = parser.parse_args()
    spec = binding()
    profiling = args.action == "profile"
    if not profiling:
        ROOT.mkdir(exist_ok=False, parents=True)
    refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Fit()
        torch.cuda.synchronize()
        stats = dict(
            binding=spec,
            axis=fit.axis,
            load_s=perf_counter() - start,
            epochs=[],
            parameters=sum(p.numel() for p in fit.net.parameters()),
        )
        print("ready", stats["load_s"], stats["parameters"], flush=True)
        best = math.inf
        for step in range(1, 2 if profiling else EPOCHS + 1):
            result = fit.epoch(64 if profiling else None)
            if profiling or step in (1, 2, 4, 6, 8, 12, 16, 20, 24):
                result["val"] = fit.validate(64 if profiling else None)
                loss = result["val"]["values"][-1]
                if not profiling and loss < best:
                    best = loss
                    stats["selected"] = step
                    torch.save(fit.net.state_dict(), ROOT / "candidate.pt")
                    (ROOT / "candidate.pt").replace(ROOT / "model.pt")
            stats["epochs"].append(result)
            print(json.dumps(result), flush=True)
        require(spec == binding(), "training implementation changed")
        stats.update(
            elapsed=perf_counter() - start,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
    stats.update(scope=scope.report(), process=usage.process())
    if profiling:
        print(json.dumps(stats))
    else:
        stats.update(model=digest(ROOT / "model.pt"))
        with (ROOT / "fit.json").open("x") as f:
            json.dump(stats, f, allow_nan=False, indent=2)
        print(digest(ROOT / "fit.json"), stats["selected"], stats["scope"])


if __name__ == "__main__":
    main()
