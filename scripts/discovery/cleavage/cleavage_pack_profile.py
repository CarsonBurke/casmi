"""Check the two CSR address maps against signed data and time the captured packing path."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_pack
from scripts.discovery import ion_bridge, rel_site_inputs
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require

BATCH = 128


def _schedule(cost: np.ndarray):
    # Interleave low and high cost rows using a deterministic permutation.
    # Include the final partial batch using repeated real owner indices.
    order = np.random.default_rng(37883).permutation(len(cost)).astype(np.int32)
    order = np.resize(order, BATCH * ((len(order) + BATCH - 1) // BATCH)).reshape(-1, BATCH)
    counts = cost[order].sum(1)
    maximum = counts.max(0)
    cases = np.unique(
        np.r_[
            0,
            len(order) - 1,
            counts.argmax(0),
            counts.argmin(0),
            np.flatnonzero(np.isin(order, cost.argmax(0)).any(1)),
        ]
    )
    return order, counts, maximum, cases


def profile(role):
    start = perf_counter()
    bridge = ion_bridge.load(role)
    sites = rel_site_inputs.load(role)
    require(bridge.menu == sites.menu and np.array_equal(bridge.index, sites.index), "unaligned site axis")
    opened = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    store = cleavage_pack.Store(bridge, sites.unique, "cuda")
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() / 2**30
    uploaded = perf_counter()
    rows, counts, maximum, cases = _schedule(store.cost)
    ids = torch.as_tensor(rows, device="cuda")
    cap = tuple(map(int, maximum))
    indices = ids[0].clone()
    store.batch(indices, *cap)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        packed = store.batch(indices, *cap)
    graph.replay()
    torch.cuda.synchronize()
    ready = perf_counter()
    for case in cases:
        indices.copy_(ids[case])
        graph.replay()
        reference = cleavage_pack.reference(bridge, sites.unique, rows[case], *cap)
        require(not bool(reference.overflow), "oracle exceeded its planned capacity")
        for name in reference._fields:
            output, target = getattr(packed, name), getattr(reference, name)
            require(output.dtype == target.dtype and torch.equal(output.cpu(), target), f"changed {name}")
    checked = perf_counter()
    pairs = []
    observed = torch.empty((len(rows), 3), device="cuda", dtype=torch.int32)
    for i, row in enumerate(ids.unbind(0)):
        indices.copy_(row)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        pairs.append((a, b))
        observed[i, 0] = packed.cut_live.sum(dtype=torch.int32)
        observed[i, 1] = packed.hit_live.sum(dtype=torch.int32)
        observed[i, 2] = packed.overflow
    count = observed.cpu().numpy()
    require(np.array_equal(count[:, :2], counts) and not count[:, 2].any(), "changed per-batch event count")
    milliseconds = np.asarray([a.elapsed_time(b) for a, b in pairs])
    return dict(
        role=role,
        bridge=bridge.sha256,
        sites=sites.sha256,
        actual_owners=len(store.cost),
        total_cuts_hits=store.cost.sum(0).tolist(),
        max_owner=store.cost.max(0).tolist(),
        batch=BATCH,
        steps=len(rows),
        capacity=cap,
        fill=(counts.mean(0) / maximum).tolist(),
        exact_cases=cases.tolist(),
        exact_rows=len(np.unique(rows[cases])),
        exact_cuts_hits=counts[cases].sum(0).tolist(),
        load_s=opened - start,
        upload_s=uploaded - opened,
        capture_s=ready - uploaded,
        check_s=checked - ready,
        replay_p50_p95_ms=np.percentile(milliseconds, [50, 95]).tolist(),
        replay_total_ms=float(milliseconds.sum()),
        resident_gib=resident,
        cuda_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        cuda_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("fit", "receiver"))
    args = parser.parse_args()
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = profile(args.role)
    stats.update(
        pack=digest(cleavage_pack.__file__),
        profile=digest(__file__),
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
