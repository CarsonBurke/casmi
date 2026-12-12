"""Confirm sparse addresses and the independent phase and support totals."""

from __future__ import annotations

import argparse

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import recurrence_routes_release as archive
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def _validate(owner, off, events, axis, support, starts, member_scan, scans):
    n = np.zeros(3, np.int64)
    seen = np.zeros(3, np.int64)
    for q in range(len(axis) - 1):
        for component in range(axis[q], axis[q + 1]):
            for i in range(starts[component], starts[component + 1]):
                if not scans[q] <= member_scan[i] < scans[q + 1]:
                    raise ValueError("crossed member acquisition")
                if i != starts[component] and member_scan[i] <= member_scan[i - 1]:
                    raise ValueError("repeated or unordered acquisition")
    counts = np.zeros((np.diff(axis).max(), 3), np.int32)
    last = np.full(counts.shape, -1, np.int32)
    for v, q in enumerate(owner):
        for j in range(128):
            p = 128 * v + j
            for e in range(off[p], off[p + 1]):
                row = events[e]
                g = int(row[0]) + 256 * row[1]
                k = axis[q] + g
                phase = row[5] & 3
                if k >= axis[q + 1] or phase > 2 or ((row[5] >> 2) & 3) > 2:
                    raise ValueError("invalid component or phase address")
                if last[g, phase] != p:
                    counts[g, phase] += 1
                    last[g, phase] = p
                n[phase] += 1
                degree = starts[k + 1] - starts[k]
                mark = row[6] + 256 * ((row[5] >> 4) & 3)
                projected = row[7] + 256 * (row[5] >> 6)
                if not (mark < degree and 2 <= projected <= degree and 0 < row[10] <= support[k, phase]):
                    raise ValueError("invalid projected occupancy")
                if row[8] == 0 or row[9] == 0 or row[11] >= 64:
                    raise ValueError("invalid encoded residual or major branch")
                if row[2] < 128 and (row[3] > 1 or not (0 < (row[4] & 7) < 8) or row[4] >= 16):
                    raise ValueError("invalid K1 direction or transfer")
                if row[2] >= 128 and (row[2] & 15) > 12:
                    raise ValueError("invalid K2 transfer")
        if v == len(owner) - 1 or owner[v + 1] != q:
            for g in range(axis[q + 1] - axis[q]):
                for r in range(3):
                    if support[axis[q] + g, r] != counts[g, r]:
                        raise ValueError("wrong candidate support")
                    seen[r] += counts[g, r]
                    counts[g, r] = 0
    return n, seen


def verify(role, pin):
    stats = {}
    x = archive.load(role, pin, stats=stats)
    receipt, _ = archive.columns(role, pin)
    columns = (x.owner, x.off, x.events, x.axis, x.support, x.starts, x.member_scan, x.scans)
    counts, seen = _validate(*columns)
    require(
        counts.tolist() == receipt["stats"]["windows"] and seen.tolist() == receipt["stats"]["support"],
        "changed window totals",
    )
    # Decode a noncontiguous set of heavy, average and empty slots.
    slots = np.unique(np.r_[np.arange(0, len(x.off) - 1, 509), np.argmax(np.diff(x.off))])
    sample = x.decode(slots)
    require(
        np.all(sample["projected"] >= 2)
        and np.all(sample["siblings"] <= sample["supported"])
        and np.all(np.abs(sample["errors"]) <= 1)
        and np.array_equal(sample["scan"], x.member_scan[sample["member"]]),
        "invalid sparse decoder",
    )
    print(role, stats, counts.tolist(), seen.tolist(), len(sample["slot"]), usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", help="One or more role=pin pairs")
    args = parser.parse_args()
    with usage.Scope() as scope:
        for target in args.roles:
            verify(*target.split("=", 1))
    print(scope.report(), flush=True)
