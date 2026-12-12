"""Post-Forward CPU proof on the signed, instrument-corrected, unlabelled Direct projection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v34 import fast_correction, slate_inputs, slate_model
from scripts.v34 import slate_model_issue as baseline
from scripts.v34 import slate_physics_domains as domains
from scripts.v34.slate_physics import digest, receipt, require

PHYSICS = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
SCORES = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"


def inputs():
    axes, slots = baseline.axes()
    evidence = domains.load(PHYSICS, baseline.PROJECTION)
    roster = receipt(slate_inputs.ROOT, baseline.PROJECTION)
    path = slate_inputs.checked(slate_inputs.ROOT / "owner.npy", roster["files"]["owner.npy"])
    owners = np.load(path, mmap_mode="r", allow_pickle=False)
    publication = slate_inputs.ROOT / "model_domains"
    signed = receipt(publication, SCORES)
    require(
        signed["slots"] == slots
        and signed["allow_promotion"] is False
        and signed["physics"] == PHYSICS
        and signed["calibration"] == physical.PACKAGE
        and signed["projection"] == baseline.PROJECTION
        and signed["edges"] == 1_681_201
        and signed["scored"] == len(owners) == 34_615,
        "wrong projection or coverage",
    )
    for module in (physical, slate_inputs, baseline, domains, slate_model):
        file = Path(module.__file__)
        require(digest(file) == signed["sources"][file.name], f"wrong source {file.name}")
    require(digest(publication / "scores.npz") == signed["predictions"], "reference drift")
    with np.load(publication / "scores.npz", allow_pickle=False) as archive:
        reference = {k: archive[k] for k in ("raw", "conditional", "shared")}
    args = (
        physical.PhysicalIssuer.load(baseline.CALIBRATION),
        axes["scan_ids"],
        axes["rows"],
        axes["off"],
        evidence["obs"],
        evidence["global"],
        axes["slot_off"],
        axes["slot_instance"],
    )
    return args, owners, reference


def _slow(args):
    values = slate_model.potentials(*args[:6])
    return {name: slate_model.aggregate(v, *args[6:]) for name, v in values.items()}


def _check(values, expected, owners, mask):
    report = {}
    for name, v in values.items():
        keep = np.ones(len(mask), bool) if name == "raw" else mask
        require(np.array_equal(np.isfinite(v), keep) and np.isnan(v[~keep]).all(), "incorrect support")
        want = expected[name][keep]
        actual = v[keep]
        owner = owners[keep]
        before = np.lexsort((-want, owner))
        after = np.lexsort((-actual, owner))
        same_owner = np.diff(owner[before]) == 0
        tie = same_owner & ((np.diff(want[before]) == 0) != (np.diff(actual[before]) == 0))
        report[name] = dict(
            unequal=int(np.count_nonzero(actual != want)),
            order=int(np.count_nonzero(before != after)),
            ties=int(np.count_nonzero(tie)),
            max=float(np.max(np.abs(actual - want), initial=0)),
        )
    return report


def graph_major(args, owners, published):
    """Reorder the identical signed bytes to the physical grid's runtime layout."""
    issuer, ids, rows, off, obs, g, slot_off, slot_instance = args
    take = np.lexsort((ids, rows))
    inverse = np.empty_like(take)
    inverse[take] = np.arange(len(take))
    counts = np.diff(off)[take]
    offsets = np.r_[0, counts.cumsum()]
    measured = np.empty_like(obs, subok=False)
    for lo in range(0, len(take), 4096):
        ix = take[lo : lo + 4096]
        hi = lo + len(ix)
        a, b = offsets[lo], offsets[hi]
        source = np.arange(a, b) + np.repeat(off[ix] - offsets[lo:hi], counts[lo:hi])
        measured[a:b] = obs[source]
    pos = inverse[slot_instance]
    reordered = issuer, ids[take], rows[take], offsets, measured, g[take], slot_off, pos
    # Separate layout-dependent rounding in the final matrix-vector readout
    # from arithmetic changes in the actual incident-edge algorithm.
    root = slate_inputs.ROOT / "model_domains"
    meta = receipt(root, SCORES)
    arrays = []
    for name in ("forward.npy", "basis.npy"):
        path = slate_inputs.checked(root / name, meta["files"][name])
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False)[take])
    values = slate_model.readout(issuer, *arrays)
    expected = {k: slate_model.aggregate(v, slot_off, pos) for k, v in values.items()}
    compare = _check(expected, published, owners, np.ones(len(owners), bool))
    print(json.dumps({"reordered_signed_basis_vs_original": compare}), flush=True)
    require(not any(r["order"] or r["ties"] for r in compare.values()), "layout changed published order")
    return reordered, expected


def run(layout, args, owners, expected):
    # Warm the exact memory layout and dtypes on one real scan. Do not time
    # file digest verification, page faults, Numba specialization or grading.
    issuer, ids, rows, off, obs, g, _, _ = args
    take = np.flatnonzero(ids == ids[0])
    end = len(take)
    count = int(off[take[0] + 1] - off[take[0]])
    one = (
        issuer,
        ids[take],
        rows[take],
        np.arange(end + 1) * count,
        obs[(off[take, None] + np.arange(count)).ravel()],
        g[take],
        np.arange(end + 1),
        np.arange(end),
    )
    _slow(one)
    fast_correction.score(*one, np.arange(end) < 2)
    times = []
    for k in (None, 2, 2, None, 0, 5, 25, len(owners)):
        start = perf_counter()
        if k is None:
            scores, stats = _slow(args), {"edges": 1_681_201}
        else:
            scores, stats = fast_correction.score(
                *args, lambda raw, k=k: fast_correction.select_top(raw, owners, k)
            )
        elapsed = perf_counter() - start
        times.append(elapsed)
        mask = np.ones(len(owners), bool)
        if k is not None:
            mask = fast_correction.select_top(expected["raw"], owners, k)
        report = _check(scores, expected, owners, mask)
        print(json.dumps(dict(layout=layout, k=k, seconds=elapsed, **stats, parity=report)), flush=True)
        require(
            not any(v["unequal"] or v["order"] or v["ties"] for v in report.values()),
            "score or order changed",
        )
    return dict(times=times, top_two_speedup=(times[0] + times[3]) / (times[1] + times[2]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("scan", "graph", "both"), default="both")
    layout = parser.parse_args().layout
    with Scope() as scope:
        args, owners, expected = inputs()
        result = {}
        if layout in ("scan", "both"):
            result["scan_order"] = run("scan", args, owners, expected)
        if layout in ("graph", "both"):
            args, reordered = graph_major(args, owners, expected)
            result["graph_order"] = run("graph", args, owners, reordered)
    print(json.dumps(dict(**result, usage=process(), scope=scope.report())))
