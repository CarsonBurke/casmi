"""Captured production operator boundary on real FIT graph inputs with dense simulated upstream gradients."""

from time import perf_counter

import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import atom_fields, atom_links, atom_reduce
from scripts.discovery import atom_context_store as store
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery.atom_reduce_profile import original
from scripts.discovery.refit_model_data import require


def check(table, L):
    b, h, p, k = 128, 4, 128, 8
    pos = torch.arange(0, len(table.index), 19, dtype=torch.int32, device="cuda")
    n = table.lengths(pos)
    pos = pos[(n > L - 8) & (n <= L)][: b * k]
    g = table.gather(pos, L)
    require(len(pos) == b * k, "too few real positions")
    w = torch.randn(288, 16, device="cuda", requires_grad=True)
    links = torch.randn(17, h, device="cuda")
    links[0] = 0
    links.requires_grad_()
    dtype = torch.bfloat16
    dots = torch.randn(b, h, p, k, L, device="cuda", dtype=dtype, requires_grad=True)
    influence = torch.randn(b, p, h, device="cuda").softmax(1).requires_grad_()
    ids = torch.arange(9, device="cuda") * 32
    gradients = tuple(
        torch.randn(*shape, dtype=typ, device="cuda")
        for shape, typ in (((b * k, L, 144), dtype), ((b * k, h, L, L), dtype), ((b, k, h), torch.float32))
    )

    def run(mode):
        with torch.autocast("cuda", dtype=dtype):
            if mode == "fast":
                x = atom_fields.lookup(g.atom, w)
                a = atom_links.adjacency(g, links, dtype)
                y = atom_reduce.evidence(dots, g.valid, influence, 32**-0.5)
            else:
                x = F.embedding(g.atom + ids, w).flatten(-2).to(dtype)
                at = (g.src * L + g.dst).long()
                code = g.bond.new_zeros(b * k, L * L).scatter_(1, at, g.bond).view(b * k, L, L)
                a = (
                    F.embedding(code + code.transpose(1, 2), links, padding_idx=0)
                    .permute(0, 3, 1, 2)
                    .to(dtype)
                )
                reduce = atom_reduce.reference if mode == "fp32" else original
                y = reduce(dots, g.valid.view(b, k, L), influence, 32**-0.5)
        return x, a, y, *torch.autograd.grad((x, a, y), (w, links, dots, influence), gradients)

    reference = run("fp32")
    streams = []
    for mode in ("torch", "fast"):
        run(mode)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(mode)
        streams.append((graph, out))
        graph.replay()
        previous = [z.clone() for z in out]
        graph.replay()
        require(all(torch.equal(a, b) for a, b in zip(out, previous, strict=True)), "repeat")
        errors = [
            ((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-8)).item()
            for a, b in zip(reference, out, strict=True)
        ]
        print(L, mode, errors, flush=True)
        require(errors[:2] == [0.0, 0.0] and (mode != "fast" or max(errors) <= 0.001), "precision")
    blocks = []
    for i in range(16):
        for arm in (i % 2, 1 - i % 2):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(4):
                streams[arm][0].replay()
            end.record()
            blocks.append((arm, start, end))
    torch.cuda.synchronize()
    ms = [sum(a.elapsed_time(b) for j, a, b in blocks if j == arm) / 64 for arm in range(2)]
    print(L, ms, ms[0] / ms[1], torch.cuda.max_memory_reserved() / 2**30, flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        t = perf_counter()
        torch.manual_seed(123)
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            table = store.load("fit", store.PINS["fit"], menus.fit()[0])
            for L in (24, 32):
                check(table, L)
    print(perf_counter() - t, usage.process(), scope.report())
