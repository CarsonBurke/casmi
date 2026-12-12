"""Observation-only guard against displaced controls entering retained mark neighborhoods."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_physical_resolve, path_scan_table, recurrence_batch_segments
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_recurrence_censor_20261212")
RULES = ("other_scan", "compatible", "polarity", "expanded")
SHIFT = rr.SHIFT


@njit(cache=True)
def collisions(axis, starts, member_scan, mark, scans, scan, retained):
    """Return bits of retained collision rules in each raw mass window."""
    flags = np.zeros((len(starts) - 1, 3), np.uint8)
    for q in range(len(axis) - 1):
        for g in range(axis[q], axis[q + 1]):
            for j in range(starts[g], starts[g + 1]):
                s = member_scan[j]
                if s < scans[q] or s >= scans[q + 1]:
                    raise ValueError("crossed scan address")
                source = scan[s]
                m = np.float64(mark[j, 0])
                a = np.float64(source[0])
                for k in range(retained.shape[1]):
                    p = retained[q, k]
                    r = np.float64(p[0])
                    b = np.float64(p[2])
                    if r <= 0.0 or r > b - 0.55 or p[7] != source[1]:
                        continue
                    gap = m - r
                    limit = 5e-6 * (m + r) + 2e-5
                    if abs(gap) > SHIFT + limit:
                        continue
                    other = int(p[5]) + scans[q]
                    pmz = a if s > other else b
                    compatible = p[6] == source[2] and abs(a - b) <= pmz * 1e-5
                    for phase in range(3):
                        shift = 0.0 if phase == 0 else (SHIFT if phase == 1 else -SHIFT)
                        delta = abs(gap + shift)
                        if delta > limit:
                            continue
                        flags[g, phase] |= 8
                        if delta <= 5e-6 * min(m + shift, r):
                            flags[g, phase] |= 4
                            if compatible:
                                flags[g, phase] |= 2
                                if s != other:
                                    flags[g, phase] |= 1
    return flags


def census(support, flags):
    total = support.sum(axis=0, dtype=np.int64)
    direct = (support > 0).sum(axis=0)

    def excess(values):
        return values[0] - 0.5 * (values[1] + values[2])

    report = dict(total=total.tolist(), components=direct.tolist(), excess=float(excess(total)))
    for i, name in enumerate(RULES):
        positions = (flags & (1 << i)) != 0
        occupied = (support * positions).sum(axis=0, dtype=np.int64)
        approved = support[~positions.any(axis=1)]
        preserved = approved.sum(axis=0, dtype=np.int64)
        report[name] = dict(
            any=int(positions.any(axis=1).sum()),
            conflict=occupied.tolist(),
            fraction=(occupied / total).tolist(),
            retained=preserved.tolist(),
            retained_excess=float(excess(preserved)),
            fraction_excess=float(excess(preserved) / excess(total)),
            covered=(approved > 0).sum(axis=0).tolist(),
        )
    return report


def inputs(role):
    require(role in recurrence_batch_segments.PINS, "wrong role")
    receipt, columns = rr.columns(role, recurrence_batch_segments.PINS[role])
    fields = ("axis", "starts", "member_scan", "mark", "scans", "scan", "support")
    x = {c.path.name: c.read()[0] for c in columns if c.path.name in fields}
    if role == "fit":
        from scripts.discovery import rel_ions

        source = rel_ions.load_fit()
    else:
        source = observed_physical_resolve.load(role)["products"].source
        require(source.sha256 == receipt["origin"]["bridge"], "other product role")
    info, _ = path_scan_table.columns(role)
    require(
        data.sha(source.owners) == receipt["origin"]["physical"] == info["roster"]
        and data.sha(source.values) == info["values"]
        and len(source.owners) + 1 == len(x["axis"]) == len(x["scans"])
        and len(x["member_scan"]) == x["starts"][-1]
        and x["axis"][-1] == len(x["starts"]) - 1,
        "inconsistent physical acquisition order",
    )
    support = x.pop("support")
    return support, collisions(retained=source.values, **x)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = dict(implementation=data.digest(__file__), sources={})
        for role in ("history", "prospective"):
            doc["sources"][role] = recurrence_batch_segments.PINS[role]
            report = census(*inputs(role))
            print(role, report, usage.process(), flush=True)
            doc[role] = report
        root = ROOT / "censor.json"
        with root.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
        print(data.digest(root), flush=True)
    print(scope.report(), flush=True)
