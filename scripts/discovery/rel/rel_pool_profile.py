"""Check the fused shared-site pooling VJP and profile paired CUDA graph replays."""

from __future__ import annotations

import json
from statistics import median

import torch

from casmi import usage
from casmi.inverse.rel_pool import pool, reference
from scripts.discovery.refit_model import configure


def fixture(b: int, k: int, s: int, dtype, scale=1.0):
    """Match the reader dimensions. Repeat coarse codes much more frequently than fine ones."""
    table = torch.randn(b, 16384, 16, dtype=dtype, device="cuda").mul_(scale).requires_grad_()
    codes = torch.empty(b, k, s, 4, device="cuda", dtype=torch.int16)
    for column, limits in enumerate(((1, 64), (1024, 1536), (4096, 8192), (8192, 16384))):
        codes[..., column].random_(*limits)
    count = torch.randint(0, s + 1, (b, k, 1), device="cuda")
    count[:, 0] = 0
    count[:, -1] = s
    codes.masked_fill_((torch.arange(s, device="cuda") >= count)[..., None], 0)
    upstream = torch.randn(b, k, 48, device="cuda")
    return table, codes, upstream


def step(fn, table, codes, upstream):
    result = fn(table, codes)
    return result, torch.autograd.grad(result, table, upstream)[0]


def compare(actual, expected):
    y, g = actual
    target, grad = expected
    diff = g.float().sub_(grad)
    return {
        "max_abs": (y - target).abs().max().item(),
        "grad_max_abs": diff.abs().max().item(),
        "grad_relative_l2": (diff.norm() / grad.float().norm()).item(),
        "nonzero_empty": int(y[:, 0].count_nonzero()),
        "nonzero_padding_grad": int(g[:, 0].count_nonzero()),
    }


def capture(fn, inputs):
    step(fn, *inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = step(fn, *inputs)
    graph.replay()
    return graph, results


def bench(graphs, repeat=12):
    times = [[] for _ in graphs]
    for i in range(repeat):
        for j in (i % 2, 1 - i % 2):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graphs[j].replay()
            b.record()
            times[j].append((a, b))
    torch.cuda.synchronize()
    return [median(a.elapsed_time(b) for a, b in arm) for arm in times]


def report():
    configure()
    torch.manual_seed(37883)
    stress = fixture(3, 29, 47, torch.float32, 120.0)
    extreme = compare(step(pool, *stress), step(reference, *stress))
    inputs = fixture(256, 128, 48, torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    fused, actual = capture(pool, inputs)
    fused_gb = torch.cuda.max_memory_allocated() / 2**30
    torch_graph, expected = capture(reference, inputs)
    baseline = compare(actual, expected)
    # Change both the address stream and the score table in place after capture.
    # The same static replay must reflect both changes.
    with torch.no_grad():
        inputs[0].normal_()
        inputs[1].copy_(inputs[1].flip(-2))
    fused.replay()
    torch_graph.replay()
    changed = compare(actual, expected)
    torch_graph_ms, fused_ms = bench((torch_graph, fused))
    return dict(
        stress=extreme,
        normal=baseline,
        mutated=changed,
        torch_ms=torch_graph_ms,
        fused_ms=fused_ms,
        speedup=torch_graph_ms / fused_ms,
        fused_gib=fused_gb,
        paired_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        paired_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = report()
    stats.update(process=usage.process(), scope=scope.report())
    print(json.dumps(stats, allow_nan=False), flush=True)
    for section in ("stress", "normal", "mutated"):
        error = stats[section]
        if error["nonzero_empty"] or error["nonzero_padding_grad"]:
            raise RuntimeError("padding contributed a score or gradient")
        if error["max_abs"] > (0.001 if section == "stress" else 2e-5) or error["grad_relative_l2"] > 0.001:
            raise RuntimeError("forward/backward disagreement")


if __name__ == "__main__":
    main()
