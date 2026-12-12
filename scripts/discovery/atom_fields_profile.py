"""Captured interleaved categorical field embedding forward and weight gradient."""

from time import perf_counter

import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import atom_fields
from scripts.discovery.atom_context_store import ATOM_SIZES
from scripts.discovery.refit_model_data import digest, require


def check(n, L, bf16, timed):
    sizes = torch.tensor(ATOM_SIZES, dtype=torch.int32, device="cuda")
    ids = (torch.rand(n, L, 9, device="cuda") * sizes).int()
    ids[:, L // 2 :] = 0
    fields = torch.arange(9, device="cuda") * 32
    weight = torch.randn(288, 16, device="cuda", requires_grad=True)
    dtype = torch.bfloat16 if bf16 else torch.float32
    grad = torch.randn(n, L, 144, device="cuda", dtype=dtype)

    def step(fused):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if fused:
                x = atom_fields.lookup(ids, weight)
            else:
                x = F.embedding(ids + fields, weight).flatten(2).to(dtype)
        return x, torch.autograd.grad(x, weight, grad)[0]

    y = step(False)
    z = step(True)
    repeat = step(True)
    require(torch.equal(y[0], z[0]) and torch.equal(z[1], repeat[1]), "value or repeat")
    diff = y[1] - z[1]
    ratio = (diff.norm() / y[1].norm()).item()
    print(n, L, dtype, "max", diff.abs().max().item(), "rel", ratio, flush=True)
    require(ratio < 1e-5, "inaccurate gradient")
    if not timed:
        return
    pairs = []
    for fused in (False, True):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            v = step(fused)
        pairs.append((g, v))
    times = []
    for i in range(20):
        for arm in (i % 2, 1 - i % 2):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                pairs[arm][0].replay()
            b.record()
            times.append((arm, a, b))
    torch.cuda.synchronize()
    ms = [sum(a.elapsed_time(b) for j, a, b in times if j == arm) / 200 for arm in range(2)]
    print(
        "time", L, ms, "gain", ms[0] / ms[1], "reserve", torch.cuda.max_memory_reserved() / 2**30, flush=True
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        t = perf_counter()
        torch.manual_seed(123)
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            check(37, 29, False, False)
            check(51, 43, True, False)
            for L in (24, 32):
                check(1024, L, True, True)
    print(digest(atom_fields.__file__), perf_counter() - t, usage.process(), scope.report())
