"""Graph-only attachment pretraining on authenticated FIT drawings without menu or measurement access."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import masked_partners as model
from scripts.discovery import atom_context_store as store
from scripts.discovery import masked_partners_build as build
from scripts.discovery import path_archive, path_device
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = build.ROOT
MASK = "358964b2008cdeaffadaea13bcc192dd52012836cec112e5658323d902f868e3"
BATCH = 1024
BUCKETS = (24, 32, 48, 64, 96)
EPOCHS = 4


def binding():
    return dict(
        mask=MASK,
        graph=build.GRAPH,
        batch=BATCH,
        buckets=list(BUCKETS),
        epochs=EPOCHS,
        train=digest(__file__),
        source={
            x.__name__: digest(x.__file__)
            for x in (model, model.atom_ion, model.atom_fields, model.atom_links, store, build)
        },
        keys=list(model.TRUNK),
        promotion=False,
    )


def load():
    doc = read_receipt(ROOT / "receipt.json", MASK)
    require(
        doc["source"] == build.GRAPH and doc["program"] == digest(build.__file__), "different mask builder"
    )
    cols = build.columns()
    n = doc["rows"]
    cols["pairs"] = path_archive.Column("fit", ROOT / "pairs.u8", doc["payload"], "u1", (n, 8))

    def stage(key):
        c = cols[key]
        _, dst, _ = c.read(lambda c: path_device._Bytes(c.size, "cuda"))
        require(c.size == dst.cursor, "short input")
        dtype = torch.uint8 if key == "pairs" else torch.int32
        return key, dst.data.view(dtype).view(c.shape)

    with ThreadPoolExecutor(max_workers=min(grant(), 3)) as pool:
        data = dict(pool.map(stage, sorted(cols, key=lambda k: -cols[k].size)))
    mask = data.pop("pairs")
    graph = store.GraphTable(index=torch.arange(n, device="cuda", dtype=torch.int32), **data)
    require(graph.atom_off.numel() == n + 1, "wrong graph count")
    return graph, mask


def schedule(ids, bucket, shuffle):
    """One visit per real drawing, with a fully masked row to round off the final batch."""
    if shuffle:
        ids = ids[torch.randperm(len(ids), device="cuda")]
    ix = ids[torch.argsort(bucket[ids], stable=True)]
    pad = (-len(ix)) % BATCH
    ix = torch.nn.functional.pad(ix, (pad, 0), value=0).view(-1, BATCH)
    if shuffle:
        ix = ix[torch.randperm(len(ix), device="cuda")]
    widths = bucket[ix[:, -1]].tolist()
    return ix, [BUCKETS[v] for v in widths]


def credit(x):
    return (x > 1.0e-5).float() + 0.5 * (x.abs() <= 1.0e-5)


class Fit:
    def __init__(self):
        self.table, self.mask = load()
        active = self.mask[:, 0] != 255
        held = self.mask[:, 7] == 0
        self.rows = torch.nonzero(active & ~held).flatten().int()
        self.bucket = torch.bucketize(
            self.table.atom_off.diff(), torch.tensor(BUCKETS, device="cuda", dtype=torch.int32)
        )
        self.test = schedule(torch.nonzero(active & held).flatten().int(), self.bucket, False)
        self.net = model.Partners().cuda()
        self.lr = torch.zeros((), device="cuda")
        self.optim = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr,
            fused=True,
            capturable=True,
            betas=(0.9, 0.95),
            weight_decay=0.02,
        )
        self.ids = torch.zeros(BATCH, dtype=torch.int32, device="cuda")
        self.total = torch.zeros(4, device="cuda")
        self.steps = 0
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.weights = torch.tensor([1.0, 2.0, 1.0], device="cuda")
        steps = EPOCHS * ((len(self.rows) + BATCH - 1) // BATCH)
        f = torch.arange(1, steps + 1, device="cuda") / steps
        self.rates = 0.0006 * torch.where(
            f < 0.035, f / 0.035, 0.55 + 0.45 * torch.cos((f - 0.035) * torch.pi / 0.965)
        )

    def forward(self, ids, L):
        rows = self.mask[ids]
        g = self.table.gather(ids, L)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.net(g, rows)
        return rows, output, model.objective(output, rows)

    def step(self, L):
        self.optim.zero_grad(set_to_none=True)
        _, _, loss = self.forward(self.ids, L)
        (self.weights * loss).sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optim.step()
        self.total[:3].add_(loss.detach())
        self.total[3].add_(norm)

    def epoch(self, profile):
        start = perf_counter()
        ids, widths = schedule(self.rows, self.bucket, True)
        self.total.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        events = []
        sequence = range(len(ids))
        if profile:
            sequence = sorted(set(range(96)) | {widths.index(L) for L in set(widths)})
        with torch.cuda.stream(stream):
            for j in sequence:
                L = widths[j]
                self.ids.copy_(ids[j])
                self.lr.copy_(self.rates[self.steps])
                if self.steps < 4:
                    self.step(L)
                else:
                    if L not in self.graphs:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                            self.step(L)
                        self.graphs[L] = graph
                    if profile:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                    self.graphs[L].replay()
                    if profile:
                        b.record()
                        events.append((L, a, b))
                self.steps += 1
        torch.cuda.current_stream().wait_stream(stream)
        values = (self.total / len(sequence)).tolist()
        require(
            np.isfinite(values).all() and int(self.optim.state[self.net.start.weight]["step"]) == self.steps,
            "bad train",
        )
        report = dict(step=self.steps, values=values, seconds=perf_counter() - start)
        if profile:
            report["timing"] = {
                L: [widths.count(L), float(np.median([a.elapsed_time(b) for k, a, b in events if k == L]))]
                for L in {k for k, _, _ in events}
            }
        return report

    @torch.no_grad()
    def validate(self):
        t = perf_counter()
        saved = []
        nces = []
        for ids, L in zip(*self.test, strict=True):
            rows, (margin, short, _), loss = self.forward(ids, L)
            counts = (rows[:, :2] != 255).sum()
            nces.append(torch.stack((counts, counts * loss[0], counts * counts.float().log())))
            saved.append(torch.stack((margin, short, rows[:, 6].float()), 1))
        number, total, null = torch.stack(nces).sum(0).tolist()
        margin, short, shell = torch.cat(saved).unbind(1)
        require(bool(torch.isfinite(margin + short).all()), "nonfinite read")
        report = dict(nce=total / number, null=null / number)
        for name, live in dict(
            all=shell > 0, one=shell >= 16, two=shell >= 24, both=(shell % 8 > 0) & (shell >= 16)
        ).items():
            values = torch.stack(
                (
                    credit(margin),
                    credit(short),
                    torch.nn.functional.softplus(-margin),
                    torch.nn.functional.softplus(-short),
                ),
                1,
            )
            count = int(live.sum())
            report[name] = [count, *((values * live[:, None]).sum(0) / max(count, 1)).tolist()]
        report["seconds"] = perf_counter() - t
        return report


def main(profile):
    start = perf_counter()
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(41207)
    fit = Fit()
    stats = dict(binding=binding(), loaded=perf_counter() - start, drawings=len(fit.rows), passes=[])
    print("ready", stats["loaded"], stats["drawings"], flush=True)
    best = float("inf")
    for epoch in range(1, (1 if profile else EPOCHS) + 1):
        point = fit.epoch(profile)
        point["val"] = fit.validate()
        stats["passes"].append(point)
        print(epoch, point, flush=True)
        loss = point["val"]["all"][3]
        if not profile and loss < best:
            best = loss
            stats["selected"] = epoch
            torch.save(fit.net.trunk(), ROOT / "candidate.pt")
            (ROOT / "candidate.pt").replace(ROOT / "trunk.pt")
    stats.update(seconds=perf_counter() - start, peak=torch.cuda.max_memory_reserved() / 2**30)
    if not profile:
        (ROOT / "trunk.pt").chmod(0o400)
        stats["weights"] = digest(ROOT / "trunk.pt")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("profile", "fit"))
    profile = p.parse_args().action == "profile"
    with usage.Scope() as scope:
        report = main(profile)
    report.update(process=usage.process(), scope=scope.report())
    path = ROOT / ("profile.json" if profile else "fit.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2)
    path.chmod(0o400)
    print(digest(path), report["seconds"], report["peak"], report["process"], report["scope"])
