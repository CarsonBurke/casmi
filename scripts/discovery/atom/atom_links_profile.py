"""Symmetry and gradient accuracy on directed, padded and reversed chain fixtures."""

from time import perf_counter

import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import atom_links
from scripts.discovery.atom_context_store import GraphBatch
from scripts.discovery.refit_model_data import digest, require


def inputs(n, h, L, dtype):
    k = torch.arange(2 * L, dtype=torch.int32, device="cuda")[None, :]
    active = k < torch.randint(0, L, (n, 1), device="cuda")
    src = torch.where(active, k, 0)
    dst = torch.where(active, k + 1, 0)
    bond = torch.randint(1, 17, src.shape, dtype=torch.int32, device="cuda") * active
    g = GraphBatch(None, torch.ones((n, L), device="cuda", dtype=torch.bool), src, dst, bond)
    w = torch.randn(17, h, device="cuda")
    w[0] = 0
    w.requires_grad_()
    grad = torch.randn(n, h, L, L, device="cuda", dtype=dtype).transpose(2, 3)

    def original():
        at = (src * L + dst).long()
        codes = bond.new_zeros(n, L * L).scatter_(1, at, bond).view(n, L, L)
        return F.embedding(codes + codes.transpose(1, 2), w, padding_idx=0).permute(0, 3, 1, 2).to(dtype)

    def run(fused):
        a = atom_links.adjacency(g, w, dtype) if fused else original()
        return a, torch.autograd.grad(a, w, grad)[0]

    return run


def verify(shape, dtype):
    run = inputs(*shape, dtype)
    y = run(False)
    z = run(True)
    repeat = run(True)
    require(all(torch.equal(a, b) for a, b in zip(z, repeat, strict=True)), "repeat")
    require(torch.equal(y[0], z[0]), "adjacency")
    diff = y[1] - z[1]
    print(
        shape,
        dtype,
        "max",
        diff.abs().max().item(),
        "relative",
        (diff.norm() / y[1].norm()).item(),
        flush=True,
    )
    torch.testing.assert_close(y[1], z[1], atol=0.001, rtol=1e-5)


def profile(L):
    run = inputs(2048, 4, L, torch.bfloat16)
    graphs = []
    for fused in (False, True):
        run(fused)
        stream = torch.cuda.current_stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out = run(fused)
        graphs.append((g, out))
    intervals = []
    for i in range(16):
        for j in (i % 2, 1 - i % 2):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                graphs[j][0].replay()
            end.record()
            intervals.append((j, start, end))
    torch.cuda.synchronize()
    means = [sum(a.elapsed_time(b) for i, a, b in intervals if i == j) / 80 for j in range(2)]
    print(
        "profile",
        L,
        "ms",
        means,
        "speedup",
        means[0] / means[1],
        "reserve",
        torch.cuda.max_memory_reserved() / 2**30,
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        t = perf_counter()
        torch.manual_seed(14)
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            for shape in [(7, 3, 17), (256, 4, 48), (128, 4, 104)]:
                for dtype in (torch.float32, torch.bfloat16):
                    verify(shape, dtype)
            for L in (48, 32):
                profile(L)
    print(digest(atom_links.__file__), perf_counter() - t, usage.process(), scope.report())
