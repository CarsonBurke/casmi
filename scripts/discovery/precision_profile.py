"""Time the complete per-batch ion precision operator on representative shapes."""

import json

import torch

from casmi import usage
from casmi.inverse.ion_precision import SmallSolve, reweight


def measure():
    device = "cuda"
    b, h, k, p = 64, 4, 23, 128
    sig = torch.randn(b, h, k, p, device=device, requires_grad=True)
    weights = torch.randn(b, k, device=device).softmax(-1).requires_grad_()
    seen = torch.randn(b, h, p, device=device).softmax(-1).requires_grad_()
    dy = torch.randn_like(seen)

    def step():
        return torch.autograd.grad(reweight(sig, weights, seen), (sig, weights, seen), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            ref = step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = step()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(100):
            graph.replay()
        b.record()
    torch.cuda.current_stream().wait_stream(stream)
    for x, y in zip(result, ref, strict=True):
        torch.testing.assert_close(x, y)
    return a.elapsed_time(b) / 100


if __name__ == "__main__":
    with usage.Scope() as scope:
        for k in (15, 23):
            d = torch.randn(256, k, 128, device="cuda") * (4 / (k * 128) ** 0.5)
            g = (d @ d.mT + torch.eye(k, device="cuda")).requires_grad_()
            x = torch.randn(256, k, 1, device="cuda", requires_grad=True)
            y = torch.randn_like(x)
            actual = SmallSolve.apply(g, x)
            ref = torch.linalg.solve(g, x)
            torch.testing.assert_close(actual, ref, rtol=1e-5, atol=4e-6)
            for a, b in zip(
                torch.autograd.grad(actual, (g, x), y), torch.autograd.grad(ref, (g, x), y), strict=True
            ):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=1.5e-5)
        ms = measure()
    print(
        json.dumps(
            dict(
                ms=ms,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
                scope=scope.report(),
                process=usage.process(),
            )
        )
    )
