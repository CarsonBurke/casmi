"""Validate the exact public adapters against their signed physical axes."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_context_store as store
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery.refit_model_data import require


def check(m):
    t = perf_counter()
    table = store.load(m.role, store.PINS[m.role], m)
    loaded = perf_counter()
    pos = torch.arange(m.sid.size, dtype=torch.int32, device="cuda")
    n = table.lengths(pos)
    ids = np.r_[-1, np.unique(m.sid[m.valid])]
    require(
        np.array_equal(ids[table.index.cpu().numpy()], m.sid.ravel())
        and np.array_equal((n > 0).cpu().numpy(), m.valid.ravel()),
        "lost or swapped position",
    )
    bins = torch.bincount(n.long()).cpu().numpy()
    cap = len(bins) - 1
    stride = 997
    p = pos[::stride]
    batch = table.gather(p, cap)
    require(
        torch.equal(batch.valid.sum(-1), n[p].long()) and not batch.atom[~batch.valid].any(),
        "padding or sizes",
    )
    degree = torch.zeros_like(batch.valid, dtype=torch.int32)
    for x in (batch.src, batch.dst):
        degree.scatter_add_(1, x.long(), (batch.bond > 0).int())
    require(torch.equal(degree.clamp_max(6), batch.atom[..., 1]), "degree check")
    ids = table.index[p]
    packed = (batch.atom << table.shift).sum(-1)
    require(
        torch.equal(
            packed[batch.valid],
            table.atom[(table.atom_off[ids, None] + torch.arange(cap, device="cuda"))[batch.valid]],
        ),
        "atom packing",
    )
    edges = batch.src + (batch.dst << 8) + (batch.bond << 16)
    live = batch.bond > 0
    require(
        torch.equal(
            edges[live], table.bond[(table.bond_off[ids, None] + torch.arange(2 * cap, device="cuda"))[live]]
        ),
        "edge packing",
    )
    # Test graph capture under non-contiguous input as produced by strided sampling.
    pool = torch.cuda.CUDAGraph()
    with torch.cuda.graph(pool):
        captured = table.gather(p, cap)
    pool.replay()
    require(all(torch.equal(a, b) for a, b in zip(batch, captured, strict=True)), "graph replay")
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(50):
        pool.replay()
    t1.record()
    t1.synchronize()
    print(
        m.role,
        "staging",
        loaded - t,
        "total",
        perf_counter() - t,
        "max",
        cap,
        "positions",
        len(p),
        "us",
        t0.elapsed_time(t1) * 20,
        "GiB",
        torch.cuda.max_memory_reserved() / 2**30,
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        check(menus.fit()[0])
        for menu in menus.products().values():
            check(menu)
        check(menus.w1())
    print(usage.process(), scope.report())
