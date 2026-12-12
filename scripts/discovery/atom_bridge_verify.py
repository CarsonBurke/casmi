"""Exhaustively verify GPU bridge CSR endpoints and independently rounded component masses."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_bridge_store as store
from scripts.discovery import atom_deployment_graphs as extra
from scripts.discovery import atom_deployment_release as release
from scripts.discovery.refit_model_data import require


def lengths(role):
    if role == "deployment":
        p = extra.inputs.ROOT
        doc = build.read_receipt(p / "receipt.json", release.PIN)
    else:
        p = build.graphs.ROOT / role
        doc = build.read_receipt(p / "receipt.json", build.graphs.PINS[role])
    ao = build.read(p, doc, "atom_off", "<i4", (doc["counts"]["atom_off"],))
    if role == "deployment":
        return np.r_[lengths("fit"), np.diff(ao, prepend=np.int32(0))]
    return np.diff(ao)


def check(role):
    t = perf_counter()
    x = store.deployment(store.DEPLOYMENT) if role == "deployment" else store.load(role, store.PINS[role])
    elapsed = perf_counter() - t
    n = torch.tensor(lengths(role), device="cuda")
    require(
        n.shape == x.total.shape and all(y.is_contiguous() and y.device == n.device for y in x), "wrong axis"
    )
    count = x.offsets.diff()
    good = (
        (count >= 0) & (count <= (n - 1).clamp_min(0)) & torch.isfinite(x.total) & ((x.total > 0) == (n > 0))
    ).all()
    e = torch.zeros((), device="cuda", dtype=torch.float64)
    for start in range(0, len(x.u), 1 << 20):
        s = slice(start, min(start + (1 << 20), len(x.u)))
        edge = torch.arange(s.start, s.stop, dtype=torch.int32, device="cuda")
        ids = torch.searchsorted(x.offsets, edge, right=True, out_int32=True) - 1
        sizes = n[ids]
        good &= ((x.u[s] < sizes) & (x.v[s] < sizes) & (x.u[s] != x.v[s])).all() & (x.mass[s] > 0).all()
        total = x.total[ids].double()
        error = (x.mass[s].double().sum(1) - total).abs() / total
        e = torch.maximum(e, error.max())
    require(bool(good) and e < 1.3e-7, "incorrect endpoint or mass")
    print(
        role,
        elapsed,
        perf_counter() - t,
        len(n),
        len(x.u),
        int(count.max()),
        float(e),
        torch.cuda.max_memory_reserved() / 2**30,
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in ("history", "prospective", "w1", "fit", "deployment"):
            check(role)
    print(usage.process(), scope.report())
