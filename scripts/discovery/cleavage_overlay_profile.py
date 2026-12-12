"""Captured correction costs and native parity on all historical bridge and ring occurrences."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_environment, cleavage_two_pack
from scripts.discovery import cleavage_overlay_table as adaptive
from scripts.discovery import cleavage_two_profile, ion_bridge_live, ion_two_cut
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def check(table, index, source, original, restored):
    cut, candidate, live, roots = source
    old_root, old_environment = original
    draw = index.flatten()[candidate]
    ptr = table.overlay.lookup[draw]
    active = (ptr >= 0) & live
    require(
        torch.equal(old_root[~active], roots[~active])
        and torch.equal(old_environment[~active], restored[~active]),
        "unaffected input changed",
    )
    address = ptr[active, None] + cut[active][:, 2:4].int()
    raw = table.overlay.root[address]
    require(torch.equal(roots[active], raw), "wrong uncontracted root")
    values = table.overlay.counts[address].int()
    x = values[:, :, 1] - values.flip(1)[:, :, 0]
    order = cut[active][:, 4:5].int()
    x[:, :, 14] -= torch.where(order == 4, 0, order - 1)
    x[:, :, 15] -= (order == 4).int()
    via = raw.flip(1)
    pi = ((via[:, :, 2] & 8) != 0) | ((via[:, :, 3] >> 4) == 1) | ((via[:, :, 3] >> 4) == 2)
    sub = x.flip(1).clone()
    sub[:, :, 4] = sub[:, :, 1:5].sum(2) * pi
    sub[:, :, 3] = x.flip(1)[:, :, 3:5].sum(2)
    y = values[:, :, 2] - sub
    target = torch.cat((x, y), -1).float()
    require(
        torch.equal(restored[active], (target / (1 + target)).bfloat16()), "uncontracted chemistry mismatch"
    )
    return torch.stack(
        (
            live.sum(),
            active.sum(),
            ((roots != old_root).any(2) & active[:, None]).sum(),
            ((restored != old_environment).any(2) & active[:, None]).sum(),
            ((restored != old_environment).any(2) & (roots == old_root).all(2) & active[:, None]).sum(),
        )
    )


def run(table, paired, rows, capacities):
    c, h, r, e = map(int, capacities)
    ids = torch.as_tensor(rows, device="cuda")
    active = ids[0].clone()

    def prep():
        return table.store.batch(active, c, h), paired.batch(active, c, r, e), table.store.index[active]

    gather, (b, t, index) = cleavage_two_profile._capture(prep)
    args = ((b.cut, b.candidate, b.cut_live, b.roots), (t.ring, t.ring_candidate, t.ring_live, t.ring_roots))

    def before():
        return tuple(cleavage_environment.environment(table.sites, index, *a[:3]) for a in args)

    def after():
        return tuple(table.overlay.apply(table.sites, index, *a) for a in args)

    cheap, previous = cleavage_two_profile._capture(before)
    corrected, current = cleavage_two_profile._capture(after)
    # Interleave the unchanged chemistry with and without endpoint substitution.
    timing = []
    for i, row in enumerate(ids.unbind()):
        active.copy_(row)
        gather.replay()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        first, second = (corrected, cheap) if i % 2 else (cheap, corrected)
        events[0].record()
        first.replay()
        events[1].record()
        second.replay()
        events[2].record()
        timing.append(events)
    torch.cuda.synchronize()
    elapsed = np.array([[a.elapsed_time(b), b.elapsed_time(c)] for a, b, c in timing])
    elapsed[1::2] = elapsed[1::2, ::-1]
    stat = []
    occupied = set()
    sample = []
    for row, host in zip(ids.unbind(), rows, strict=True):
        if tuple(host) in occupied:
            continue
        occupied.add(tuple(host))
        active.copy_(row)
        gather.replay()
        require(not bool(b.overflow | t.overflow), "capacity mismatch")
        cheap.replay()
        original = [(a[-1].clone(), prior) for a, prior in zip(args, previous, strict=True)]
        corrected.replay()
        stat.append(
            torch.stack(
                [check(table, index, a, o, v) for a, o, v in zip(args, original, current, strict=True)]
            )
        )
        sample.append(row)
    # Call the same hooks as the unchanged physical learner and ring decoder.
    b2, _, ctx = table.context(active, (c, h))
    require(torch.equal(ctx, current[0]) and torch.equal(b2[0].roots, b.roots), "table activation mismatch")
    exact2 = paired.batch(active, c, r, e)
    env2 = table.ring_context(active, exact2)
    require(
        torch.equal(env2, current[1]) and torch.equal(exact2.ring_roots, t.ring_roots), "ring hook mismatch"
    )
    counts = torch.stack(stat).sum(0)
    return dict(
        steps=len(rows),
        distinct=len(occupied),
        owners=int(torch.unique(torch.stack(sample)).numel()),
        capacities=[c, r],
        before_after_us=(1000 * np.percentile(elapsed, [50, 95, 100], axis=0)).tolist(),
        k1_ring_counts=counts.tolist(),
    )


def profile():
    table = adaptive.Table("historical")
    bridge = ion_bridge_live.load()
    pair = ion_two_cut.load("historical", bridge)
    paired = cleavage_two_pack.Store(table.store, bridge, pair, ion_bridge_live.unique_sites())
    cost = np.column_stack((table.cost, paired.cost))
    burdens = (
        table.affected[bridge.index]
        * (np.diff(bridge.cut_off)[bridge.index] + np.diff(pair.ring_off)[bridge.index])
    ).sum(1)
    balanced, counts = cleavage_two_profile.balanced(cost)
    typical = run(table, paired, balanced, counts.max(0))
    # Use the 32 highest actual raw-correction loads together, on their own cap.
    heavy = np.argsort(-burdens, kind="stable")[:32].astype(np.int32)
    worst = run(table, paired, np.tile(heavy, (27, 1)), cost[heavy].sum(0))
    return dict(
        typical=typical,
        worst=worst,
        owner_affected=int((burdens > 0).sum()),
        owner_burden=np.percentile(burdens, [50, 90, 95, 99, 100]).tolist(),
        retained_gib=torch.cuda.memory_allocated() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    configure()
    start = perf_counter()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = profile()
    stats.update(
        elapsed_s=perf_counter() - start,
        process=usage.process(),
        scope=scope.report(),
        receipt=adaptive.PIN,
        activation=digest(adaptive.__file__),
        profile=digest(__file__),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)
