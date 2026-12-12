"""Stage-by-stage timing on the signed receiver physical menu, without answers.

Timing uses only CUDA events inside CUDA graphs. External events partition
a replay at the actual torch operator calls, including the adjoints. The
separate plain replay has no profiling events within it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import pairwise
from time import perf_counter

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from casmi import usage
from casmi.inverse import path_reader
from scripts.discovery import cleavage_fit, ion_bridge, ion_two_cut, path_reader_fit, rel_site_inputs
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def observed():
    start = perf_counter()
    one = ion_bridge.load("receiver")
    two = ion_two_cut.load("receiver", one)
    sites = rel_site_inputs.load("receiver")
    require(one.menu == two.menu == sites.menu and np.array_equal(one.index, sites.index), "wrong K2 order")
    table = path_reader_fit.Physical(one, two, sites.unique)
    ids, _, _ = cleavage_fit.schedule(table.cost, 1, path_reader_fit.BATCH)
    order = torch.as_tensor(ids[0], device="cuda")
    torch.cuda.synchronize()
    print("ready", one.sha256, two.sha256, sites.sha256, "seconds", perf_counter() - start, flush=True)
    return table, order


def adjoint(table):
    """Synthetic, zero-mean per-owner directional derivative. No target lookup."""
    x = torch.randn((path_reader_fit.BATCH, table.store.width), device="cuda")
    return (x - x.mean(1, keepdim=True)) / len(x)


def step(net, table, ids, upstream, trace=None):
    net.zero_grad(set_to_none=True)
    x = table.batch(ids, table.sentinel)
    if trace:
        trace.phase = "forward"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = net(*x)
    if trace:
        trace.phase = "backward"
    y.backward(upstream)
    return y.detach(), x[0][0].overflow | x[3].batch.overflow


def capture(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        result = fn()
    g.replay()
    return g, result


def plain(net, table, ids, upstream, order):
    graph, (y, overflow) = capture(lambda: step(net, table, ids, upstream))
    intervals = []
    ok = torch.ones((), dtype=torch.bool, device="cuda")
    for row in order[:16]:
        ids.copy_(row)
        first, last = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        first.record()
        graph.replay()
        last.record()
        ok.logical_and_(~overflow)
        ok.logical_and_(torch.isfinite(y).all())
        intervals.append((first, last))
    require(ok.item(), "overflow or nonfinite replay")
    return [round(a.elapsed_time(b), 4) for a, b in intervals]


class Trace(TorchDispatchMode):
    def __init__(self):
        self.stamps = []
        self.phase = "pack"

    def tick(self, label):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record()
        self.stamps.append((self.phase, label, event))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.phase != "pack":
            shapes = [tuple(x.shape) for x in args if isinstance(x, torch.Tensor)]
            self.tick(f"{func} {shapes}")
        return func(*args, **(kwargs or {}))

    def read(self, graph, ids, order):
        by_name = defaultdict(list)
        phases = defaultdict(list)
        for source in order[:8]:
            ids.copy_(source)
            graph.replay()
            torch.cuda.synchronize()
            ops = defaultdict(float)
            segments = defaultdict(float)
            for (phase, label, a), (_, _, b) in pairwise(self.stamps):
                us = a.elapsed_time(b) * 1000
                ops[f"{phase} {label}"] += us
                segments[phase] += us
            for k, v in ops.items():
                by_name[k].append(v)
            for k, v in segments.items():
                phases[k].append(v)
        details = {k: round(float(np.median(t)), 2) for k, t in by_name.items()}
        return dict(
            phases_us={k: round(float(np.median(t)), 2) for k, t in phases.items()},
            leaders_us=dict(sorted(details.items(), key=lambda x: -x[1])[:28]),
        )


def profile():
    table, order = observed()
    net = path_reader.Reader("coupled").cuda()
    ids = order[0].clone()
    upstream = adjoint(table)
    plain_ms = plain(net, table, ids, upstream, order)
    print("plain_ms", plain_ms, flush=True)
    trace = Trace()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()), trace:
        trace.tick("pack")
        y, overflow = step(net, table, ids, upstream, trace)
        trace.tick("end")
    details = trace.read(graph, ids, order)
    require(not overflow.item() and torch.isfinite(y).all().item(), "invalid instrumented replay")
    return dict(plain_ms=plain_ms, **details)


def run(fn=profile):
    configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = fn()
    stats.update(
        profile=digest(__file__),
        source=digest(path_reader.__file__),
        usage=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    run()
