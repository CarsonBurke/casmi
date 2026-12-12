"""Paired CUDA graph adjoints on identical physical data and synthetic cotangents."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import torch

from casmi.inverse import path_fast, path_ops, path_reader
from scripts.discovery import path_throughput as trace
from scripts.discovery.refit_model_data import digest, require


def errors(original, other):
    x, y = original.float().ravel(), other.float().ravel()
    norm = torch.linalg.vector_norm(x).clamp_min(1e-24)
    diff = y - x
    relative = torch.linalg.vector_norm(diff) / norm
    cos = torch.where(relative == 0, 1.0, torch.nn.functional.cosine_similarity(x, y, dim=0, eps=1e-24))
    return torch.stack((diff.abs().max(), relative, cos))


def probes(link, nh):
    """The FP32 input sum and a single BF16 cast define the reference."""
    data = torch.randn((nh, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    key = link[:, 0]
    grad = torch.randn((len(link), 16), device="cuda", dtype=torch.bfloat16)
    correct = torch.zeros_like(data, dtype=torch.float32).index_add_(0, key.contiguous(), grad.float())
    out = {}
    for name, op in (
        ("generic", lambda: data[key]),
        ("native_bf16", lambda: data.index_select(0, key.contiguous())),
        ("fp32", lambda: path_ops.gather(data, key)),
    ):
        (g,) = torch.autograd.grad(op(), data, grad)
        out[name] = errors(correct.bfloat16(), g).tolist()
    return out


def adjoints(net, args, direction):
    net.zero_grad(set_to_none=True)
    primary, peaks, env, second = args
    # Test the residual input path as well as the named parameter gradients.
    side = primary[1].detach().requires_grad_()
    ring = second.roots.detach().requires_grad_()
    env = env.detach().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        val = net((primary[0], side, *primary[2:]), peaks, env, second._replace(roots=ring))
    val.backward(direction)
    return dict(
        score=val.detach(),
        parameters=torch.cat([p.grad.ravel() for p in net.parameters()]),
        sides=side.grad,
        roots=ring.grad,
        environment=env.grad,
        **{n: p.grad for n, p in net.named_parameters()},
    )


def compare(old, new, table, order, direction):
    args = table.batch(order[0], table.sentinel)
    require(not (args[0][0].overflow | args[3].batch.overflow).item(), "wrong shape")
    b = args[3].batch
    isolated = probes(b.link[b.hit_live], 2 * (len(args[0][0].cut) + len(b.ring)))
    ref = adjoints(old, args, direction)
    summary = {}
    for label, net in (("repeat", old), ("next", new)):
        cand = adjoints(net, args, direction)
        metrics = {k: errors(v, cand[k]) for k, v in ref.items()}
        numbers = torch.stack(list(metrics.values())).cpu().tolist()
        values = dict(zip(metrics, numbers, strict=True))
        summary[label] = {n: values[n] for n in ("score", "parameters", "sides", "roots", "environment")}
        summary[label]["per_parameter"] = sorted(
            ((k, val) for k, val in values.items() if "." in k), key=lambda pair: -pair[1][1]
        )[:6]
        del cand
    result = dict(isolated=isolated, summary=summary)
    print("errors max/relative/cos", json.dumps(result, allow_nan=False), flush=True)
    return result


def benchmark(old, new, table, order, direction):
    ids = order[0].clone()
    pairs = ((old, "released"), (new, "revised"))
    calls = {}
    for net, name in pairs:
        calls[name] = trace.capture(lambda net=net: trace.step(net, table, ids, direction))
    times = defaultdict(list)
    ok = torch.ones((), dtype=torch.bool, device="cuda")
    differences = []
    for i, row in enumerate(order[:18]):
        ids.copy_(row)
        for _, name in pairs[:: 1 if i % 2 else -1]:
            g, (_, bad) = calls[name]
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            g.replay()
            b.record()
            times[name].append((a, b))
            ok.logical_and_(~bad)
        differences.append((calls["released"][1][0] - calls["revised"][1][0]).abs().max())
    max_delta = torch.stack(differences).max().item()
    require(ok.item() and np.isfinite(max_delta), "invalid graph replay")
    durations = {name: np.array([a.elapsed_time(b) for a, b in sequence]) for name, sequence in times.items()}
    info = dict(
        p50_p95_ms={k: np.percentile(t, (50, 95)).tolist() for k, t in durations.items()},
        speedup=float(np.median(durations["released"] / durations["revised"])),
        max_delta=max_delta,
    )
    print("comparison", json.dumps(info, allow_nan=False), flush=True)
    return info


def profile(make=path_fast.Reader):
    table, order = trace.observed()
    reference = path_reader.Reader("coupled").cuda()
    revised = make("coupled").cuda()
    with torch.no_grad():
        for p in reference.parameters():
            p.uniform_(-0.12, 0.12)
    revised.load_state_dict(reference.state_dict())
    upstream = trace.adjoint(table)
    errors = compare(reference, revised, table, order, upstream)
    info = benchmark(reference, revised, table, order, upstream)
    ids = order[0].clone()
    graph = torch.cuda.CUDAGraph()
    stamps = trace.Trace()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()), stamps:
        stamps.tick("pack")
        y, overflow = trace.step(revised, table, ids, upstream, stamps)
        stamps.tick("end")
    details = stamps.read(graph, ids, order)
    require(not overflow.item() and torch.isfinite(y).all().item(), "invalid traced replay")
    return dict(
        errors=errors,
        comparison=info,
        code=[digest(m.__file__) for m in (path_ops, path_fast)],
        benchmark=digest(__file__),
        **details,
    )


if __name__ == "__main__":
    trace.run(profile)
