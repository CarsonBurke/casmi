"""Locate signed mass censoring by compatible carrier without accessing outcomes."""

from __future__ import annotations

import json

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_physical_resolve as physical
from scripts.discovery import observed_two_channel_issue as second
from scripts.discovery.refit_model_data import require

# Frozen route counts from 40059/60, ordered (all, either endpoint clipped).
REFERENCE = {
    "prospective": {"products": (16_270_988, 38_152), "full": (15_874_298, 37_028)},
    "history": {"products": (15_864_650, 116_599), "full": (15_501_995, 116_265)},
}


@njit(cache=True)
def census(index, channel, owners, n, k1_off, k1, k2_off, k2):
    """Count routes, slots, and distinct observed peaks without dense per-route addresses."""
    routes = np.zeros((2, 2, 4), np.int64)
    # Axes all, clipped, clipped without compatible parent, clipped with compatible parent.
    slots = np.zeros((index.size, 4), np.int32)
    distinct = np.zeros_like(slots)
    measured = np.zeros((n, 96, 4), np.int32)
    seen = np.full((96, 4), -1, np.int64)
    for slot, live in enumerate(index.ravel()):
        q = slot // index.shape[1]
        owner = owners[q]
        for depth in range(2):
            off = k1_off if depth == 0 else k2_off
            hits = k1 if depth == 0 else k2
            for j in range(off[slot], off[slot + 1]):
                h = hits[j]
                p = h[0]
                if not live or p >= 96 or owner < 0 or owner >= n:
                    raise ValueError("off-axis hit")
                resolved = np.int32(channel[q, p] & 15 != 0)
                product = h[4] + 256 * h[5]
                loss = h[6] + 256 * h[7]
                a = product == 32767 or product == 32768
                b = loss == 32767 or loss == 32768
                key = np.int32(a) + 2 * np.int32(b)
                routes[depth, resolved, key] += 1
                for c in range(3 if key else 1):
                    field = 2 + resolved if c == 2 else c
                    slots[slot, field] += 1
                    measured[owner, p, field] += 1
                    if seen[p, field] != slot:
                        distinct[slot, field] += 1
                        seen[p, field] = slot
    return routes, slots, distinct, measured


def describe(routes, slots, distinct, measured):
    counts = routes.sum(axis=0)
    total, clipped = int(counts.sum()), int(counts[:, 1:].sum())
    require(
        slots.sum(axis=0).tolist()
        == measured.sum(axis=(0, 1)).tolist()
        == [total, clipped, *counts[:, 1:].sum(axis=1).tolist()]
        and np.all(distinct <= slots),
        "crossed route populations",
    )

    def impacts(rows):
        return dict(
            supported=int(np.count_nonzero(rows[:, 0])),
            hit=int(np.count_nonzero(rows[:, 1])),
            multiple=int(np.sum(rows[:, 1] > 1)),
            resolved=int(np.count_nonzero(rows[:, 3])),
        )

    return dict(
        total=total,
        clipped=clipped,
        unresolved=counts[0].tolist(),
        resolved=counts[1].tolist(),
        k1=routes[0].tolist(),
        k2=routes[1].tolist(),
        event_slots=impacts(slots),
        peak_slots=impacts(distinct),
        event_owners=impacts(measured.sum(axis=1)),
        peak_owners=impacts((measured > 0).sum(axis=1)),
        slot_peaks=distinct.sum(axis=0).tolist(),
        owner_peaks=(measured > 0).sum(axis=(0, 1)).tolist(),
    )


def audit(role):
    require(role in REFERENCE, "unknown raw role")
    views = physical.load(role)
    for p in second.MENUS:
        v = views.pop(p)
        b = second.load(role, p, v)
        result = describe(
            *census(v.index, v.channel, v.owner, len(v.source.owners), v.hit_off, v.hits, b.off, b.hits)
        )
        require((result["total"], result["clipped"]) == REFERENCE[role][p], "changed precision census")
        print(role, p, json.dumps(result), flush=True)
        del b, v


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in REFERENCE:
            audit(role)
    print(usage.process(), scope.report())
