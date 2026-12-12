"""Check exact CUDA-graph neighborhood inputs on every signed historical bridge and ring."""

from __future__ import annotations

import json

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_environment as env
from casmi.inverse import cleavage_pack, cleavage_two_pack
from scripts.discovery import ion_bridge_live, ion_two_cut
from scripts.discovery.cleavage_two_profile import _capture, _timings, balanced
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def profile():
    bridge = ion_bridge_live.load()
    ring = ion_two_cut.load("historical", bridge)
    raw = ion_bridge_live.unique_sites()
    single = cleavage_pack.Store(bridge, raw, "cuda")
    paired = cleavage_two_pack.Store(single, bridge, ring, raw)
    sites = torch.as_tensor(raw, device="cuda")
    rows, counts = balanced(np.column_stack((single.cost, paired.cost)))
    ids = torch.as_tensor(rows, device="cuda")
    active = ids[0].clone()
    c, h, r, e = map(int, counts.max(0))

    def prepare():
        return single.batch(active, c, h), paired.batch(active, c, r, e), single.index[active]

    zero, (b, t, index) = _capture(prepare)
    right = (sites, index, t.ring, t.ring_candidate, t.ring_live)
    left = (sites, index, b.cut, b.candidate, b.cut_live)
    first, near = _capture(lambda: env.environment(*left))
    second, ring_out = _capture(lambda: env.environment(*right))

    def both():
        return env.environment(*left), env.environment(*right)

    joined, _ = _capture(both)
    ms = _timings(active, ids, zero, (first, second))
    total = _timings(active, ids, zero, (joined,))[:, 0]
    # Count physical paths on unique queries only. Static padding repeats
    # the cheapest owner many times, so this check explicitly deduplicates.
    used = np.zeros(len(bridge.index), dtype=bool)
    keep = torch.empty((len(active),), dtype=torch.bool, device="cuda")
    live = torch.zeros((2,), device="cuda", dtype=torch.int64)
    nonzero = torch.zeros((2, 32), device="cuda", dtype=torch.int64)
    collapsed = torch.zeros_like(live)
    for row, query in zip(ids.unbind(), rows, strict=True):
        active.copy_(row)
        zero.replay()
        first.replay()
        second.replay()
        take = np.zeros(len(query), dtype=bool)
        for j, k in enumerate(query):
            take[j] = not used[k]
            used[k] = True
        keep.copy_(torch.as_tensor(take))
        require(not bool(b.overflow | t.overflow), "capacity overflow")
        for i, (actual, source) in enumerate(((near, left), (ring_out, right))):
            require(torch.equal(actual, env.reference(*source).bfloat16()), "different environment")
            _, _, cut, candidate, mask = source
            mask = mask & keep[candidate // single.width]
            collapsed[i] += ((cut[:, 0] == cut[:, 1]) & mask).sum()
            live[i] += mask.sum()
            nonzero[i] += ((actual != 0) & mask[:, None, None]).sum((0, 1))
    require(used.all(), "missing owner")
    require(live.tolist() == [int(single.cost[:, 0].sum()), int(paired.cost[:, 0].sum())], "missed rows")
    return dict(
        k1=bridge.sha256,
        k2=ring.sha256,
        owners=len(used),
        batch=len(active),
        steps=len(rows),
        width=single.width,
        capacities=[c, r],
        exact=live.tolist(),
        collapsed=collapsed.tolist(),
        field_exposure=dict(zip(env.FIELDS, nonzero.T.tolist(), strict=True)),
        k1_p50_p95_ms=np.percentile(ms[:, 0], [50, 95]).tolist(),
        ring_p50_p95_ms=np.percentile(ms[:, 1], [50, 95]).tolist(),
        both_p50_p95_ms=np.percentile(total, [50, 95]).tolist(),
        padded_output_gb_s=128 * (c + r) / np.median(total) / 1e6,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = profile()
    stats.update(
        implementation=digest(env.__file__),
        profile=digest(__file__),
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
