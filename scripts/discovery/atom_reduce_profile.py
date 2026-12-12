"""Interleaved captured graph tests for local atom-ion evidence and adjoints."""

from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import atom_reduce
from scripts.discovery.refit_model_data import digest, require


def original(dots, valid, influence, scale):
    atom = (dots * scale).masked_fill(~valid[:, None, None], -1e4).logsumexp(-1)
    atom = atom.float() - valid.sum(-1).clamp_min(1).float().log()[:, None, None]
    atom = atom.masked_fill(~valid.any(-1)[:, None, None], 0.0)
    return (atom * influence.transpose(1, 2)[..., None]).sum(2).transpose(1, 2)


def inputs(b, h, p, k, n, dtype):
    dots = torch.randn(b, h, p, k, n, device="cuda", dtype=dtype, requires_grad=True)
    valid = torch.rand(b, k, n, device="cuda") < 0.8
    valid[:, 0] = False
    valid[:, 1] = False
    valid[:, 1, 0] = True
    weight = torch.randn(b, p, h, device="cuda").softmax(1).requires_grad_(True)
    grad = torch.randn(b, h, k, device="cuda").transpose(1, 2)

    def run(f):
        out = f(dots, valid, weight, 32**-0.5)
        return out, *torch.autograd.grad(out, (dots, weight), grad)

    return run


def verify(shape, dtype):
    run = inputs(*shape, dtype)
    y = run(atom_reduce.reference)
    z = run(atom_reduce.evidence)
    repeat = run(atom_reduce.evidence)
    require(all(torch.equal(a, b) for a, b in zip(z, repeat, strict=True)), "non-deterministic")
    errors = []
    for a, b in zip(y, z, strict=True):
        error = a.float() - b.float()
        errors.append([error.abs().max().item(), (error.norm() / a.float().norm().clamp_min(1e-8)).item()])
    print(shape, dtype, errors, flush=True)
    require(
        all(abs_err < 2e-5 or (dtype == torch.bfloat16 and rel < 0.001) for abs_err, rel in errors),
        "numerical discrepancy",
    )


def profile(n):
    run = inputs(256, 4, 128, 8, n, torch.bfloat16)
    graphs = []
    for fn in (original, atom_reduce.evidence):
        run(fn)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(fn)
        graphs.append((graph, out))
    intervals = []
    for i in range(24):
        for j in (i % 2, 1 - i % 2):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                graphs[j][0].replay()
            end.record()
            intervals.append((j, start, end))
    torch.cuda.synchronize()
    means = [sum(a.elapsed_time(b) for i, a, b in intervals if i == j) / 120 for j in range(2)]
    print(
        "profile",
        n,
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
            for shape in [(3, 3, 33, 6, 17), (3, 4, 128, 8, 48), (6, 4, 128, 3, 104)]:
                for dtype in (torch.float32, torch.bfloat16):
                    verify(shape, dtype)
            for n in (48, 32):
                profile(n)
    print(digest(atom_reduce.__file__), perf_counter() - t, usage.process(), scope.report())
