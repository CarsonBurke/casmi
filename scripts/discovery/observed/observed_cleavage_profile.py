"""Frozen historical adapter parity, then a full raw inference sample without outcomes."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import cleavage_fit, cleavage_issue, ion_bridge_live, observed_bridge_issue
from scripts.discovery import observed_cleavage as core
from scripts.discovery import refit_model as base
from scripts.discovery.observed_cleavage import require

FIT = "815a2128e5d787efc0eaddb77fa69a28de1bcc8aa671d46c7fc2596bd7639dfe"


def parity(nets):
    source = cleavage_fit.Table("historical")
    bridge = ion_bridge_live.load()
    raw = core.adapter(bridge, sites=ion_bridge_live.unique_sites())
    require(np.array_equal(source.store.cost, raw.store.cost), "different physical shape")
    rows, _, cap = cleavage_fit.schedule(source.store.cost, 1, cleavage_fit.BATCH)
    for block in rows[0]:
        ids = torch.as_tensor(block, device="cuda")
        a, b = source.batch(ids, cap), raw.batch(ids, cap)
        require(
            a[4:] == b[4:]
            and all(torch.equal(x, y) for x, y in zip((*a[0], *a[1:4]), (*b[0], *b[1:4]), strict=True)),
            "changed batch",
        )
    reference = cleavage_issue.increments(nets, source)
    effect = cleavage_issue.increments(nets, raw)
    diff = (reference - effect).abs()
    rms = float(diff.square().mean().sqrt())
    worst = float(diff.max())
    print("reference", tuple(reference.shape), cap, rms, worst, flush=True)
    require(torch.equal(effect, reference), "increment mismatch")


def profile():
    base.configure()
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    nets = cleavage_issue.models(FIT)
    print("startup", perf_counter() - start, flush=True)
    parity(nets)
    print("proof", perf_counter() - start, flush=True)
    t = perf_counter()
    raw = observed_bridge_issue.load("history")
    opened = perf_counter() - t
    effects = core.increments(nets, raw, raw)
    print(
        "raw",
        effects.shape,
        "load",
        opened,
        "compute",
        perf_counter() - t - opened,
        "seconds",
        perf_counter() - start,
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(
        torch.cuda.max_memory_allocated() / 2**30,
        torch.cuda.max_memory_reserved() / 2**30,
        usage.process(),
        scope.report(),
    )
