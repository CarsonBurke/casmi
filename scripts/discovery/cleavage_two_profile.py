"""Profile K2 decoding without reading any ranking outcome or training target."""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_pack as k1
from casmi.inverse import cleavage_two_features as decode
from casmi.inverse import cleavage_two_pack as k2
from scripts.discovery import ion_bridge_live, ion_two_cut
from scripts.discovery.cleavage_features_profile import distances, summarize
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def balanced(cost, owners=32):
    # Deal the largest event bags across blocks first. A fixed offer order
    # remains intact. Repeat only the cheapest padding owners in the tail.
    blocks = (len(cost) + owners - 1) // owners
    ids = np.argsort(cost[:, -1], kind="stable").astype(np.int32)
    rows = np.pad(ids, (blocks * owners - len(ids), 0), mode="edge").reshape(owners, blocks)
    rows[1::2] = rows[1::2, ::-1]
    rows = rows.T.copy()
    return rows, cost[rows].sum(1)


def _capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn()
    graph.replay()
    return graph, out


def _timings(active, ids, first, graphs):
    events = []
    for row in ids.unbind():
        active.copy_(row)
        first.replay()
        ts = [torch.cuda.Event(enable_timing=True) for _ in range(len(graphs) + 1)]
        ts[0].record()
        for graph, end in zip(graphs, ts[1:], strict=True):
            graph.replay()
            end.record()
        events.append(ts)
    torch.cuda.synchronize()
    return np.array([[a.elapsed_time(b) for a, b in pairwise(t)] for t in events])


def profile():
    bridge = ion_bridge_live.load()
    paired = ion_two_cut.load("historical", bridge)
    sites = ion_bridge_live.unique_sites()
    single = k1.Store(bridge, sites, "cuda")
    two = k2.Store(single, bridge, paired, sites)
    resident = torch.cuda.memory_allocated()
    rows, counts = balanced(np.column_stack((single.cost, two.cost)))
    c, h, r, e = map(int, counts.max(0))
    ids = torch.as_tensor(rows, device="cuda")
    active = ids[0].clone()
    values = torch.as_tensor(bridge.values.copy(), device="cuda")
    zero, (one, peaks) = _capture(lambda: (single.batch(active, c, h), values[active]))
    gather, b = _capture(lambda: two.batch(active, c, r, e))
    base, roots = _capture(lambda: decode.roots(b))
    inventory, sides = _capture(lambda: decode.sides(one, b))
    observations, marks = _capture(lambda: decode.marks(b, peaks, two.width))
    graphs = (gather, base, inventory, observations)
    root_errors, side_errors, mark_errors = [], [], []
    for ix, batch in enumerate(rows):
        active.copy_(ids[ix])
        zero.replay()
        for g in graphs:
            g.replay()
        require(not bool(one.overflow | b.overflow), "underestimated batch capacity")
        oracle = k2.reference(bridge, paired, sites, batch, c, r, e)
        for key, actual, expected in zip(k2.Batch._fields, b, oracle, strict=True):
            require(torch.equal(actual.cpu(), expected), f"different K2 {key} in batch {ix}")
        root_errors.append(distances(roots, decode.roots_reference(b), b.ring_live))
        side_errors.append(distances(sides, decode.sides_reference(one, b), b.hit_live))
        mark_errors.append(distances(marks, decode.marks_reference(b, peaks, two.width), b.hit_live))
    times = _timings(active, ids, zero, graphs)

    # An extra capture gives aggregate latency with no Python between kernels.
    def grouped():
        packed = two.batch(active, c, r, e)
        return decode.roots(packed), decode.sides(one, packed), decode.marks(packed, peaks, two.width)

    combined, _ = _capture(grouped)
    total = _timings(active, ids, zero, (combined,))[:, 0]
    return dict(
        k1=bridge.sha256,
        k2=paired.sha256,
        measured_owners=int(len(np.unique(rows))),
        steps=len(rows),
        owners=rows.shape[1],
        capacities=[c, h, r, e],
        padded_cases=counts.sum(0).tolist(),
        widths=[two.width, len(bridge.cuts), len(paired.ring), len(paired.hits)],
        pack_p50_p95_ms=np.percentile(times[:, 0], [50, 95]).tolist(),
        roots=summarize(root_errors, [s + x for s in ("u_", "v_") for x in decode.ROOT_FIELDS], times[:, 1]),
        sides=summarize(
            side_errors, [s + x for s in ("frag_", "loss_") for x in decode.SIDE_FIELDS], times[:, 2]
        ),
        marks=summarize(mark_errors, decode.MARK_FIELDS, times[:, 3]),
        total_p50_p95_ms=np.percentile(total, [50, 95]).tolist(),
        live_events_per_s=int(1000 * counts[:, 3].sum() / total.sum()),
        padded_features_gb_s=(r + 2 * e) * 64 / np.median(total) / 1e6,
        resident_gib=resident / 2**30,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = profile()
    stats.update(
        features=digest(decode.__file__),
        pack=digest(k2.__file__),
        profile=digest(__file__),
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
