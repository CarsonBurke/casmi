"""Check the concatenated GPU CSR and all product references."""

from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_bridge_store as k1
from scripts.discovery import atom_bridge_verify as bridge
from scripts.discovery import atom_two_store as k2
from scripts.discovery.refit_model_data import require


def check(role):
    t = perf_counter()
    if role == "deployment":
        first = k1.deployment(k1.DEPLOYMENT)
        table = k2.deployment(k2.DEPLOYMENT)
    else:
        first = k1.load(role, k1.PINS[role])
        table = k2.load(role, k2.PINS[role])
    table.check(first)
    loaded = perf_counter()
    sizes = torch.tensor(bridge.lengths(role), device="cuda")
    count = table.offsets.diff()
    start, num = table.layout.unbind(dim=1)
    good = (
        (count >= 0)
        & (count <= 256)
        & (start >= 0)
        & (num >= 0)
        & (start + num <= len(table.pairs))
        & ((count > 0) == (num > 0))
    ).all()

    def chunks(n):
        for lo in range(0, n, 1 << 20):
            yield torch.arange(lo, min(n, lo + (1 << 20)), dtype=torch.int32, device="cuda")

    for edge in chunks(len(table.span)):
        d = torch.searchsorted(first.offsets, edge, right=True, out_int32=True) - 1
        span = table.span[edge]
        tin, tout = span & 127, (span >> 7) & 127
        good &= ((tin > 0) & (tout >= tin) & (tout < sizes[d]) & (span >= 0)).all()
    for edge in chunks(len(table.u)):
        d = torch.searchsorted(table.offsets, edge, right=True, out_int32=True) - 1
        good &= (
            (table.prefix[edge] >= 0)
            & (table.prefix[edge] < first.total[d])
            & (table.u[edge] < sizes[d])
            & (table.v[edge] < sizes[d])
            & (table.u[edge] != table.v[edge])
        ).all()
    offset = torch.cumsum(num, dim=0, dtype=torch.int32)
    for edge in chunks(int(offset[-1])):
        d = torch.searchsorted(offset, edge, right=True, out_int32=True)
        w = table.pairs[start[d] + edge - offset[d] + num[d]]
        i, j = w & 255, (w >> 8) & 255
        base = table.offsets[d]
        good &= ((i > j) & (i < count[d]) & (table.prefix[base + i] > table.prefix[base + j])).all()
    require(good.item(), "invalid K2 reference")
    print(
        role,
        loaded - t,
        perf_counter() - t,
        len(table.u),
        int(offset[-1]),
        torch.cuda.max_memory_reserved() / 2**30,
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in ("history", "prospective", "w1", "fit", "deployment"):
            check(role)
    print(usage.process(), scope.report())
