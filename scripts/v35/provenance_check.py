"""Exact scan and drawing controls for mixed versus uniform FoldA packing. No target scores."""

import json
from pathlib import Path

import numpy as np

from casmi.usage import Scope, process
from scripts.v34.slate_physics import GLOBAL, OBS, digest, require
from scripts.v35 import provenance

CHANNELS = (*OBS, "shared_weight_residual_change")
COUNTS = (
    "ions",
    "matched_flips",
    "missing_flips",
    "posterior_half_flips",
    "near_zero_old",
    "near_zero_new",
    "near_zero_flips",
    "at_upper_clip_new",
)


def summary(totals, n):
    return dict(
        n=int(n),
        changed=int(totals[3]),
        mean_abs=float(totals[0] / max(n, 1)),
        max_abs=float(totals[1]),
        signed=float(totals[2] / max(n, 1)),
        above_1e_minus_4=int(totals[4]),
    )


def add_deltas(acc, delta):
    absolute = np.abs(delta)
    acc[:, 0] += absolute.sum(0, dtype=float)
    acc[:, 1] = np.maximum(acc[:, 1], absolute.max(0, initial=0))
    acc[:, 2] += delta.sum(0, dtype=float)
    acc[:, 3] += np.count_nonzero(delta, axis=0)
    acc[:, 4] += (absolute > 1e-4).sum(0)


def residual(x, assignment):
    """Shared measured weights at each ion, and log(p_pred) as available in the stored grid."""
    w = np.bincount(assignment, weights=x[:, 7].clip(0, 1)) / np.bincount(assignment)
    w = w.astype(np.float32)[assignment]
    support = (x[:, 0] > 0) & (x[:, 6] == 0) & (x[:, 4] > 0) & (w > 0)
    return np.where(support, np.clip(np.log(w.clip(min=1e-6)) - x[:, 5], -10, 10), 0.0)


def observe(prev, new):
    for key in ("start", "ion_off", "candidate"):
        require(np.array_equal(prev[key], new[key]), "role or slot order changed")
    start, off = new["start"], new["ion_off"]
    counts = np.diff(start)
    owner = np.repeat(np.arange(len(counts)), counts)
    prior = owner // 2 == new["candidate"] // 2
    multi = counts[owner] > 2
    require(np.array_equal(np.add.reduceat(prior, start[:-1]), np.full(len(counts), 2)), "wrong source")
    g, h = prev["global"], new["global"]
    require(np.array_equal(g[~multi].view("u4"), h[~multi].view("u4")), "changed binary globals")
    result = {}
    groups = {"paired": multi & prior, "supplemental": multi & ~prior}
    for key, mask in groups.items():
        totals = np.zeros((len(GLOBAL), 5))
        add_deltas(totals, h[mask].astype(float) - g[mask])
        result[key] = {
            "global": {name: summary(row, mask.sum()) for name, row in zip(GLOBAL, totals, strict=True)}
        }
    a = g[:, 0] == np.maximum.reduceat(g[:, 0], start[:-1])[owner]
    b = h[:, 0] == np.maximum.reduceat(h[:, 0], start[:-1])[owner]
    result["top_sets_changed"] = int(np.logical_or.reduceat(a != b, start[:-1]).sum())
    n = np.diff(off)
    require(np.array_equal(n, n[start[owner]]), "inconsistent ion lengths")
    peak_offsets = np.r_[0, n[start[:-1]].cumsum()]
    result["multiway"] = int((counts > 2).sum())
    accum = np.zeros((2, len(CHANNELS), 5), float)
    counters = np.zeros((2, len(COUNTS)), np.int64)
    for q in range(0, len(counts), 256):
        left, right = start[[q, min(q + 256, len(counts))]]
        s = np.repeat(np.arange(left, right), n[left:right])
        ix = slice(off[left], off[right])
        x_old, x_new = prev["obs"][ix], new["obs"][ix]
        binary = ~multi[s]
        require(np.array_equal(x_old[binary].view("u4"), x_new[binary].view("u4")), "changed binary ions")
        assignment = peak_offsets[owner[s]] - peak_offsets[q] + np.arange(len(s)) - (off[s] - off[left])
        canonical = residual(x_new, assignment)
        for j, group in enumerate(groups.values()):
            mask = group[s]
            x, y = x_old[mask], x_new[mask]
            delta = np.empty((len(x), len(CHANNELS)), np.float32)
            np.subtract(y, x, out=delta[:, :-1])
            delta[:, -1] = canonical[mask] - y[:, 9]
            add_deltas(accum[j], delta)
            tiny_x = (x[:, 4] > 0) & (x[:, 4] <= 1e-8)
            tiny_y = (y[:, 4] > 0) & (y[:, 4] <= 1e-8)
            counters[j] += [
                len(x),
                np.count_nonzero(x[:, 0] != y[:, 0]),
                np.count_nonzero(x[:, 6] != y[:, 6]),
                np.count_nonzero((x[:, 1] >= 0.5) != (y[:, 1] >= 0.5)),
                tiny_x.sum(),
                tiny_y.sum(),
                np.count_nonzero(tiny_x != tiny_y),
                np.count_nonzero(y[:, 4] >= np.float32(1 - 1e-5)),
            ]
    for key, acc, counts in zip(groups, accum, counters, strict=True):
        result[key]["counts"] = dict(zip(COUNTS, map(int, counts), strict=True))
        result[key]["obs"] = {name: summary(row, counts[0]) for name, row in zip(CHANNELS, acc, strict=True)}
    return result


def run(role, sha):
    from scripts.v34 import nomination_grid, nomination_hold_grid

    prior = provenance.HISTORICAL[role]
    old = nomination_grid.load(prior) if role == "fit" else nomination_hold_grid.load(prior)[1]
    new = provenance.load(role, sha)
    return dict(historical=prior, grid=sha, **observe(old, new))


def main():
    with Scope() as scope:
        output = dict(
            code=digest(Path(__file__)), fit=run("fit", provenance.FIT), held=run("held", provenance.HELD)
        )
    output.update(usage=process(), scope=scope.report())
    dest = provenance.ROOT / "matched.json"
    with dest.open("x") as f:
        json.dump(output, f, sort_keys=True, allow_nan=False)
    print(json.dumps(dict(sha=digest(dest), usage=output["usage"], scope=output["scope"])))


if __name__ == "__main__":
    main()
