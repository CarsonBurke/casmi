"""Independent sparse reference and physical replay of recurrent device gathers."""

from __future__ import annotations

import argparse
import gc
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    cleavage_fit,
    observed_physical_resolve,
    path_reader_issue,
    recurrence_batch,
    recurrence_batch_profile,
)
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def partition(key):
    """Number distinct keys in first-observation order, independently of segment files."""
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first)
    numbering = np.empty_like(order, dtype=np.int32)
    numbering[order] = np.arange(len(first), dtype=np.int32)
    return numbering[inverse], first[order]


def reference(x, ids, cut, ring, capacity):
    """Read the physical archive only. Ignore the precomputed family and bucket ids."""
    positions = (ids[:, None] * 128 + np.arange(128)).ravel()
    keep = positions < len(x.off) - 1
    slots = positions[keep]
    count = x.off[slots + 1] - x.off[slots]
    candidate = np.repeat(np.flatnonzero(keep).astype(np.int32), count)
    obs = x.decode(slots)
    second = obs["second"]
    h1, h2, h3 = obs["hit"].T
    mode = h1 >> 5
    arc = second & (mode >= 2)

    def start(off):
        lengths = off[positions + 1] - off[positions]
        return (lengths.cumsum(dtype=np.int32) - lengths)[candidate]

    offset = np.where(arc, start(ring) + capacity, start(cut))
    left = (offset + np.where(second, h2, h1)) * 2 + np.where(second, mode & 1, h2)
    right = np.where(second, (offset + h3) * 2 + (mode != 3), 0)
    g = obs["component"]
    degree = x.starts[g + 1] - x.starts[g]
    direct, loss = obs["errors"].T
    branch = obs["carrier"]
    projected = obs["projected"]
    features = np.column_stack(
        (
            x.context[g],
            direct,
            loss,
            np.abs(direct),
            np.abs(loss),
            np.where(second, (h1 & 15) - 6, (h3 & 7) - 4),
            np.where(second, (h1 >> 4) & 1, h3 >> 3),
            obs["isotope"],
            second,
            arc,
            (branch & 15) > 0,
            (branch & 16) > 0,
            (branch & 32) > 0,
            projected,
            projected / degree,
            obs["siblings"],
            obs["supported"],
        )
    ).astype(np.float32)
    key = candidate.astype(np.int64) * len(x.context) + g
    family, first = partition(key)
    bucket, _ = partition(3 * key + obs["phase"])
    return dict(
        candidate=candidate,
        link=np.column_stack((left, right)),
        second=second,
        phase=obs["phase"],
        component=g,
        features=features,
        family=family,
        family_candidate=candidate[first],
        bucket=bucket,
        live=np.ones(len(g), bool),
    )


def check(x, store, cut, ring):
    """Heavy, scattered, repeated and terminal dummy positions, then fail closed."""
    largest = int(np.diff(x.off[::128]).argmax())
    ids = np.arange(0, len(x.owner), len(x.owner) // 12, dtype=np.int32)
    ids = np.r_[ids, np.int32(largest), np.int32(store.max_id), np.int32(ids[0])]
    selected = torch.from_numpy(ids).to(store.device)
    result = store.batch(selected)
    require(not result.overflow.item(), "overflow in sparse parity gather")
    values = reference(x, ids, cut, ring, store.c)
    for name, expected in values.items():
        got = getattr(result, name).cpu()
        dtype = torch.bfloat16 if name == "features" else torch.from_numpy(expected).dtype
        require(got.dtype == dtype, f"wrong {name} dtype")
        target = torch.from_numpy(expected).to(dtype)
        if not torch.equal(got[: len(target)], target):
            bad = torch.nonzero(got[: len(target)] != target)
            pos = tuple(bad[0].tolist())
            raise ValueError("different recurrent field", name, len(bad), pos, got[pos], target[pos])
        require(torch.count_nonzero(got[len(target) :]) == 0, f"nonzero {name} padding")
    selected[0] = store.max_id + 1
    invalid = store.batch(selected)
    require(invalid.overflow.item() and not invalid.live.any().item(), "accepted bad id")
    return len(values["candidate"])


def expand(ids, owner, width):
    """Independent expansion for the four physical schedules."""
    begin = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    lengths = np.diff(np.r_[begin, len(owner)])[ids]
    actual = lengths.sum(1)
    require(actual.max() == width, "different virtual padding")
    col = np.arange(width)[None, :]
    starts = np.cumsum(lengths, 1) - lengths
    page = np.zeros((len(ids), width), np.int32)
    page[np.arange(len(ids))[:, None], starts] = begin[ids] - starts
    # Explicitly propagate even a negative or repeated row shift.
    index = np.zeros_like(page)
    index[np.arange(len(ids))[:, None], starts] = starts
    index = np.maximum.accumulate(index, axis=1)
    return np.where(col < actual[:, None], np.take_along_axis(page, index, 1) + col, len(owner)).astype(
        np.int32
    )


def timings(store, schedule, sizes):
    batches = torch.from_numpy(schedule).to(store.device)
    ids = batches[0].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        store.batch(ids)
    torch.cuda.current_stream().wait_stream(stream)
    bad = torch.zeros((), dtype=torch.bool, device=store.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = store.batch(ids)
        bad.logical_or_(out.overflow)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rows = batches.unbind()
    begin.record()
    for group in rows:
        ids.copy_(group)
        graph.replay()
    end.record()
    end.synchronize()
    require(not bad.item(), "scheduled recurrent capacity exceeded")
    elapsed = begin.elapsed_time(end)
    probe = np.unique(np.r_[0, len(rows) - 1, sizes.argmax(0)])
    for i in probe:
        ids.copy_(rows[i])
        graph.replay()
        counts = [int(out.live.sum()), int(out.family.max()) + 1, int(out.bucket.max()) + 1]
        require(np.array_equal(sizes[i], counts), "different scheduled recurrent volume")
    return dict(batches=len(rows), ms=elapsed, us_per_batch=1000 * elapsed / len(rows))


def fit():
    plan = recurrence_batch_profile.physical("fit")
    doc, _ = rr.columns("fit", recurrence_batch.segments.PINS["fit"])
    origin = doc["origin"]
    require(data.sha(plan.owner) == origin["virtual"], "different FIT owner")
    table = SimpleNamespace(
        proof=dict(
            role="fit",
            menu=origin["menu"],
            paths=origin["paths"],
            bridges=origin["bridge"],
            virtual=len(plan.owner),
        ),
        store=SimpleNamespace(width=128, c_off=torch.from_numpy(plan.c_off).cuda()),
        extra=SimpleNamespace(r_off=torch.from_numpy(plan.r_off).cuda()),
        cost=plan.cost,
        cap=plan.cap,
        sentinel=plan.sentinel,
        router=SimpleNamespace(pad=len(plan.owner)),
    )
    ids = expand(plan.ids.reshape(-1, 128), plan.owner, plan.width)
    return table, None, plan.c_off, plan.r_off, ids


def raw(role):
    v = observed_physical_resolve.load(role)["products"]
    table = path_reader_issue.EventTable(v, role=role, policy="products")
    ids = cleavage_fit.schedule(table.cost, 1, 128)[0].reshape(-1, 128)
    return table, v, table.store.c_off.cpu().numpy(), table.extra.r_off.cpu().numpy(), ids


def run(role):
    begin = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    table, virtual, cut, ring, ids = fit() if role == "fit" else raw(role)
    stats = {}
    x, size = recurrence_batch._attach(table, role, virtual, None, 128, stats)
    print("opened", role, stats, flush=True)
    n = check(x, table.recurrent, cut, ring)
    elapsed = timings(table.recurrent, ids, size.volumes.reshape(-1, 3))
    print(
        "verified",
        role,
        n,
        elapsed,
        "wall_s",
        perf_counter() - begin,
        "allocated_GiB",
        torch.cuda.max_memory_allocated() / 2**30,
        "reserved_GiB",
        torch.cuda.max_memory_reserved() / 2**30,
        usage.process(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=tuple(recurrence_batch.PINS))
    with usage.Scope() as scope:
        torch.use_deterministic_algorithms(True)
        for role in parser.parse_args().roles:
            run(role)
            gc.collect()
            torch.cuda.empty_cache()
    print(scope.report(), flush=True)
