"""Attribute extra equalities to saturation, masking or finite precision on the signed grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.v34.slate_physics import GLOBAL, OBS, digest, require
from scripts.v35 import relation_input as audit

BASE = "5b12c0a7fd9f4d103a06e9b8b0f51758ed54cb515a69a5acde037c46f15f0c43"


def clipped(raw, g, w):
    """Class membership after ideal exact normalization, preserving monotone coordinates.

    A positive linear scale or a square root does not change equality in exact
    arithmetic. The final two x channels are deterministic functions of retained
    residual, predicted probability and the shared measurement.
    """
    x = raw[..., :14].copy()
    support = (x[..., 0] > 0) & (x[..., 6] == 0) & (x[..., 4] > 0) & (w > 0)
    x[..., 6] = support
    x[..., 7] = 0
    x[..., 9][~support] = 0
    low = [0, 0, -24, -40, 0, -40, 0, 0, 0, -10, 0, 0, 0, 0]
    high = [1, 1, 24, 40, 1, 0, 1, 0, 4, 10, 1, 1, 1, 8]
    np.clip(x, np.asarray(low, np.float32), np.asarray(high, np.float32), out=x)
    glob = g.copy()
    np.clip(
        glob[:, 1:], np.array([-40, 0, -20], np.float32), np.array([40, 1, 0], np.float32), out=glob[:, 1:]
    )
    return audit.equal(x) & audit.equal(glob)


def round_bf16(x):
    return torch.from_numpy(x).bfloat16().float().numpy()


def project(raw, g):
    """One unpadded complete scan. Peak-free scans retain their actual globals."""
    k, p = raw.shape[:2]
    x, y, w = audit.lineage.rounded_inputs(
        torch.from_numpy(raw)[None],
        torch.from_numpy(g)[None],
        torch.ones((1, k), dtype=torch.bool),
        torch.ones((1, k, p), dtype=torch.bool),
    )
    x, y, w = (v[0].numpy() for v in (x, y, w))
    active = w > 0
    observed = raw[..., :14].copy()
    observed[..., 7] = 0
    shared = audit.equal(observed) & audit.equal(g)
    exact = audit.equal(x) & audit.equal(y)
    live = x[:, active]
    used = audit.equal(live) & audit.equal(y)
    branch = audit.equal(round_bf16(live)) & audit.equal(round_bf16(y))
    return dict(
        shared=shared,
        clipped=clipped(raw, g, w),
        normal=exact,
        active=used,
        bf16=branch,
        bf16_skip=branch & audit.equal(y[:, 0]),
    ), (x[..., 6] > 0).any(axis=1)


def assignment_masks(data, assigned):
    start, off = data["start"], data["ion_off"]
    masks = {}
    support = np.zeros(start[-1], bool)
    for lo, hi in zip(start[:-1], start[1:], strict=True):
        pos = assigned.take[lo:hi]
        raw = data["obs"][off[lo] : off[hi]].reshape(hi - lo, off[lo + 1] - off[lo], 16)[pos - lo]
        result, support[lo:hi] = project(raw, data["global"][pos])
        if not masks:
            masks = {name: np.empty(start[-1], np.int64) for name in result}
        for name, value in result.items():
            masks[name][lo:hi] = value
    for small, big in (
        ("shared", "clipped"),
        ("clipped", "normal"),
        ("normal", "active"),
        ("active", "bf16_skip"),
        ("bf16_skip", "bf16"),
    ):
        require(not np.any(masks[small] & ~masks[big]), f"unexpected class split {small} to {big}")
    return masks, support


def components(masks, support, start):
    ordinal = np.arange(start[-1]) - np.repeat(start[:-1], np.diff(start))
    bit = np.int64(1) << ordinal
    nohit = np.bitwise_or.reduceat(bit * (~support), start[:-1])
    neither = np.where(support, 0, np.repeat(nohit, np.diff(start)))

    def count(x):
        return audit.count(x, start)

    added = masks["bf16"] & ~masks["active"]
    return dict(
        stages={k: audit.count(v, start, equivalence=True) for k, v in masks.items()},
        clip_or_support=count(masks["clipped"] & ~masks["shared"]),
        fp32_only=count(masks["normal"] & ~masks["clipped"]),
        bf16_extra=count(added),
        bf16_extra_neither_matched=count(added & neither),
        bf16_extra_surviving_skip=count(masks["bf16_skip"] & ~masks["active"]),
        neither_matched=count(neither),
        slots_without_match=int((~support).sum()),
    )


def attribution(data, assigned, table):
    """Count which raw coordinates varied in a newly collapsed all-scan class."""
    absorbed = table["normal"] & ~table["shared"]
    difference = {}
    maximum = {}
    owners = np.flatnonzero(np.bitwise_or.reduceat(absorbed, assigned.start[:-1]))
    groups = np.searchsorted(assigned.start[1:], assigned.slot[data["start"][:-1]], side="right")
    for j in np.flatnonzero(np.isin(groups, owners)):
        lo, hi = data["start"][j : j + 2]
        index = assigned.slot[lo:hi]
        take = assigned.take[lo:hi]
        raw = data["obs"][data["ion_off"][lo] : data["ion_off"][hi]].reshape(hi - lo, -1, 16)[take - lo]
        g = data["global"][take]
        fields = {f"obs.{name}": raw[..., i] for i, name in enumerate(OBS[:14])}
        fields.update({f"global.{name}": g[:, i] for i, name in enumerate(GLOBAL)})
        for name, array in fields.items():
            changed = absorbed[index] & ~audit.equal(array)
            if not changed.any():
                continue
            if name not in difference:
                difference[name] = np.zeros_like(absorbed)
                maximum[name] = 0.0
            difference[name][index] |= changed
            for code in np.unique(table["normal"][index][changed != 0]):
                inside = ((code >> np.arange(len(index))) & 1).astype(bool)
                maximum[name] = max(maximum[name], float(np.ptp(array[inside].astype(float), axis=0).max()))
    return {
        name: dict(pairs=audit.count(v, assigned.start)["pairs"], max_span=maximum[name])
        for name, v in difference.items()
    }


def multiplicities(active, start):
    sizes = np.bitwise_count(active)
    first = np.arange(len(active)) - np.repeat(start[:-1], np.diff(start))
    representative = (active & ((np.int64(1) << first) - 1)) == 0
    return {
        int(k): int(n) for k, n in zip(*np.unique(sizes[representative], return_counts=True), strict=True)
    }


def run():
    from casmi.usage import process

    previous = json.loads(audit.slates.grid.checked(audit.OUT / "report.json", BASE).read_bytes())
    require(digest(Path(audit.__file__)) == previous["script"], "changed source")
    data, assigned = audit.load()
    require(
        audit.lineage.physical(data)["empty_scans"] == previous["observations"]["empty_scans"],
        "changed observations",
    )
    scan, matched = assignment_masks(data, assigned)
    owner = audit.reduce_masks(scan, assigned)
    any_match = np.zeros(assigned.start[-1], bool)
    np.logical_or.at(any_match, assigned.slot, matched)
    out = dict(
        parent=BASE,
        source=digest(Path(__file__)),
        allow_promotion=False,
        per_acquisition=components(scan, matched, data["start"]),
        all_acquisitions=components(owner, any_match, assigned.start),
        channels=attribution(data, assigned, owner),
        classes=multiplicities(owner["active"], assigned.start),
    )
    for key in ("per_acquisition", "all_acquisitions"):
        for name in ("shared", "normal", "active"):
            require(out[key]["stages"][name] == previous[key]["stages"][name], "unpadded mask mismatch")
    path = audit.OUT / "precision.json"
    with path.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
    print(digest(path), process())


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        run()
    print(usage.report())
