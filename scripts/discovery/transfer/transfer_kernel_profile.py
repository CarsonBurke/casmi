"""Reproducibility and speed of the two inference reductions under CUDA graphs."""

from __future__ import annotations

import json

import torch

from casmi import usage
from casmi.inverse.residual_kernel import VOCAB, moments, moments_reference, sum_sites, sum_sites_reference
from scripts.discovery.refit_model import configure
from scripts.discovery.rel_pool_profile import bench


def fixture(b: int, k: int, dtype):
    """Disjoint code ranges per radius and exactly one occurrence per positive ID within an offer."""
    code = torch.zeros(b, k, 48, 4, device="cuda", dtype=torch.int16)
    s = torch.arange(48, device="cuda")
    for radius, (start, width) in enumerate(((1, 64), (1024, 512), (4096, 4096), (10240, 4096))):
        begin = torch.randint(width, (b, k, 1), device="cuda")
        stride = 2 * torch.randint(width // 2, (b, k, 1), device="cuda") + 1
        code[..., radius] = start + (begin + s * stride) % width
    count = torch.randint(2, 48, (b, k, 1, 1), device="cuda")
    count[:, 0] = 0
    count[:, -1] = 48
    hole = torch.rand_like(code, dtype=torch.float32) < 0.1
    code.masked_fill_((s[:, None] >= count) | hole, 0)
    logits = torch.randn(b, k, device="cuda") * 3
    avail = code.ne(0).any((-1, -2))
    logits[:, 1] = -torch.inf
    prob = logits.masked_fill(~avail, -torch.inf).softmax(1)
    selected = torch.randint(1, k + 1, (b,), device="cuda")
    selected[:4] = torch.tensor([31, 32, k - 1, k], device="cuda")
    table = torch.randn(b, VOCAB, 8, dtype=dtype, device="cuda")
    table[:, 0] = torch.nan
    return code, prob, selected, table


def capture(inputs, moment_fn, sum_fn):
    codes, prob, choice, table = inputs
    moment_fn(codes, prob, choice)
    sum_fn(codes, table)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = moment_fn(codes, prob, choice), sum_fn(codes, table)
    graph.replay()
    return graph, results


def differences(actual, expected):
    m, t = actual
    p, u, y = (m - expected[0]).abs_().amax((0, 1)).tolist()
    return dict(p=p, u=u, t=y, sites=(t - expected[1]).abs_().max().item())


def profile(b, k, dtype):
    inputs = fixture(b, k, dtype)
    torch.cuda.reset_peak_memory_stats()
    fused, actual = capture(inputs, moments, sum_sites)
    fused_gib = torch.cuda.max_memory_allocated() / 2**30
    base, expected = capture(inputs, moments_reference, sum_sites_reference)
    errors = [differences(actual, expected)]
    old = [x.clone() for x in actual]
    for _ in range(5):
        fused.replay()
        if not all(torch.equal(a, b) for a, b in zip(actual, old, strict=True)):
            raise RuntimeError("different reductions across replays")
    del old
    # Mutate all four inputs. Preserve the mask for probabilities by leaving
    # candidate slots in place while relabeling rooted IDs across the batch.
    code, prob, choice, table = inputs
    code.copy_(torch.where(code > 0, VOCAB - code, 0))
    prob.square_()
    prob.div_(prob.sum(-1, keepdim=True))
    choice.fill_(k)
    table.neg_()
    base.replay()
    fused.replay()
    errors.append(differences(actual, expected))
    base_ms, fused_ms = bench((base, fused))
    return dict(
        shape=[b, k],
        dtype=str(dtype),
        errors=errors,
        sites=code.ne(0).float().mean().item() * 48,
        bitwise_replays=5,
        fused_peak_gib=fused_gib,
        total_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        baseline_ms=base_ms,
        fused_ms=fused_ms,
        speedup=base_ms / fused_ms,
    )


def main():
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(37883)
        results = [profile(256, 128, torch.bfloat16), profile(128, 41, torch.float32)]
    print(json.dumps(dict(results=results, process=usage.process(), scope=scope.report()), allow_nan=False))
    for report in results:
        for row in report["errors"]:
            if row["p"] > 2e-6 or row["u"] > 1e-7 or row["t"] != 0 or row["sites"] > 2e-5:
                raise RuntimeError("reduction outside registered tolerance")


if __name__ == "__main__":
    main()
