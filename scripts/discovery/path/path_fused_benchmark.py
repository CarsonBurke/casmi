"""Blocked comparison of the immutable reader, row adjoints and paired kernels.

Both score replays use the same physical batch, BF16 path and module weights.
Only deterministic accumulation changes. No labels and no optimizer updates.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import torch

from casmi.inverse import path_fast, path_fused, path_kernels, path_ops, path_reader
from scripts.discovery import path_benchmark
from scripts.discovery import path_throughput as trace
from scripts.discovery.refit_model_data import digest, require

ROUNDS = 18


@torch.no_grad()
def precision(models, table, order):
    previous = torch.are_deterministic_algorithms_enabled()
    maxima = {}
    try:
        for enabled in (False, True):
            torch.use_deterministic_algorithms(enabled)
            diffs = []
            for ids in order[:ROUNDS]:
                args = table.batch(ids, table.sentinel)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = models["issued"](*args)
                    drift = torch.stack([m(*args) - y for m in models.values()])
                diffs.append(drift)
            ds = torch.stack(diffs).abs().transpose(0, 1).flatten(1)
            maxima[str(enabled)] = dict(
                max=ds.max(1).values.tolist(),
                nz=(ds > 0).sum(1).tolist(),
                n=ds.size(1),
                rms=ds.square().mean(1).sqrt().tolist(),
            )
    finally:
        torch.use_deterministic_algorithms(previous)
    print("drift", json.dumps(maxima, allow_nan=False), flush=True)
    return maxima


def paired(models, table, order, dy):
    ids = order[0].clone()
    calls = {name: trace.capture(lambda m=m: trace.step(m, table, ids, dy)) for name, m in models.items()}
    records = defaultdict(list)
    valid = torch.ones((), dtype=torch.bool, device="cuda")
    for i, row in enumerate(order[:ROUNDS]):
        ids.copy_(row)
        for name in tuple(calls)[:: 1 if i % 2 else -1]:
            g, (y, bad) = calls[name]
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            g.replay()
            b.record()
            records[name].append((a, b))
            valid.logical_and_(~bad)
            valid.logical_and_(torch.isfinite(y).all())
    require(valid.item(), "bad replay")
    times = {k: np.array([a.elapsed_time(b) for a, b in intervals]) for k, intervals in records.items()}
    result = dict(
        p10_50_95_ms={k: np.percentile(t, (10, 50, 95)).tolist() for k, t in times.items()},
        speedup={k: float(np.median(t / times["paired"])) for k, t in times.items()},
    )
    print("paired", json.dumps(result), flush=True)
    return result


def profile():
    table, order = trace.observed()
    released = path_reader.Reader("coupled").cuda()
    rows = path_fast.Reader("coupled").cuda()
    with torch.no_grad():
        for p in released.parameters():
            p.uniform_(-0.12, 0.12)
    rows.load_state_dict(released.state_dict())
    dy = trace.adjoint(table)
    both = path_fused.Reader("coupled").cuda()
    both.load_state_dict(released.state_dict())
    models = {"issued": released, "rows": rows, "paired": both}
    delta = precision(models, table, order)
    errors = path_benchmark.compare(released, both, table, order, dy)
    timings = paired(models, table, order, dy)
    graph = torch.cuda.CUDAGraph()
    stamps = trace.Trace()
    ids = order[0].clone()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()), stamps:
        stamps.tick("pack")
        y, overflow = trace.step(both, table, ids, dy, stamps)
        stamps.tick("end")
    details = stamps.read(graph, ids, order)
    require(not overflow.item() and torch.isfinite(y).all().item(), "invalid traced replay")
    require(max(delta["True"]["nz"]) == 0, "differences under deterministic reductions")
    require(errors["summary"]["next"]["parameters"][1] < 0.004, "large parameter gradient discrepancy")
    return dict(
        drift=delta,
        code=[digest(m.__file__) for m in (path_fast, path_ops, path_fused, path_kernels)],
        benchmark=digest(__file__),
        **timings,
        **details,
    )


if __name__ == "__main__":
    trace.run(profile)
