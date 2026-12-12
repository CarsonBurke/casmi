"""Authenticate an issued full-slate edge tape and replay the prior pair margins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.usage import process
from scripts.v34 import calibration_geometry as geo
from scripts.v34 import calibration_geometry_full as full
from scripts.v34 import calibration_geometry_transfer as check
from scripts.v34 import slate_physics as src


def positions(boundaries, pairs):
    """Address prior pairs directly, without materializing a dense incidence matrix."""
    source, dest = pairs.T
    lft, rgt = np.minimum(source, dest), np.maximum(source, dest)
    width = np.diff(boundaries)
    scan = np.searchsorted(boundaries[1:], lft, side="right")
    if ((lft < 0) | (rgt >= boundaries[-1]) | (lft == rgt)).any() or (rgt >= boundaries[scan + 1]).any():
        raise ValueError("invalid cross-scan or identical endpoint")
    counts = width * (width - 1) // 2
    i = lft - boundaries[scan]
    index = (counts.cumsum() - counts)[scan] + i * (2 * width[scan] - i - 1) // 2 + (rgt - lft - 1)
    return index, np.sign(dest - source)


def controls(edges, slots):
    tape = check.SIGNED / "signed.npz"
    metadata = src.receipt(check.SIGNED, check.RECEIPT)
    src.require(metadata["predictions"] == src.digest(tape), "different direct controls")
    with np.load(tape, allow_pickle=False) as scores:
        reference = scores["conditional"]
    index, sign = positions(edges.boundaries, slots)
    values = edges.margins["conditional"][index] * sign
    abs_error = np.abs(reference - values)
    changed = np.sign(values) != np.sign(reference)
    src.require(len(reference) == 9212 and abs_error.max() < 1e-10, "prior vote drift")
    return dict(
        n=len(index),
        max_abs=float(abs_error.max()),
        changed=int(changed.sum()),
        changed_max=float(np.maximum(abs(values), abs(reference))[changed].max(initial=0)),
    )


def run(physics, model):
    directory = full.ROOT / "model"
    info = src.receipt(directory, model)
    src.require(
        info["projection"] == full.PROJECTION
        and info["physics"] == physics
        and info["calibration"] == full.issue.PACKAGE
        and info["forward"] == full.issue.FORWARD
        and info["edge_order"]
        == "conditional left minus right, ascending (scan, left row, right row) with left < right"
        and not info["allow_promotion"],
        "wrong model or ordering",
    )
    src.receipt(src.ROOT, physics)
    edge = directory / "edges.npy"
    prediction = directory / "scores.npz"
    src.require(
        src.digest(edge) == info["files"]["edges.npy"] and src.digest(prediction) == info["predictions"],
        "wrong score tape",
    )
    margin = np.load(edge, allow_pickle=False, mmap_mode="r")
    fields = ("scan_ids", "rows", "off", "reuse", "slot_off", "slot_instance")
    data = dict(zip(fields, full.axes(*fields), strict=True))
    path = Path("data/tmp/v34_transfer_20261211")
    prior = src._arrays(path, src.receipt(path, src.TRANSFER), fields[:3])
    _, vote_slots = src.plan(data, prior)
    ids = data["scan_ids"]
    boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    size = np.diff(boundaries)
    left, right = geo._edges(boundaries)
    src.require(
        margin.dtype == np.float64 and margin.shape == (len(left),) and np.isfinite(margin).all(),
        "invalid margins",
    )
    edges = geo.EdgeCache(bytes.fromhex(model), boundaries, left, right, {"conditional": margin})
    direct = controls(edges, vote_slots)
    stats = geo.diagnostics(edges, "conditional")
    node = edges.project()["conditional"]
    off = data["slot_off"]
    length = np.diff(off)
    src.require((length > 0).all(), "unsupported slot")
    reread = np.add.reduceat(node[data["slot_instance"]], off[:-1]) / length
    with np.load(prediction, allow_pickle=False) as tape:
        recorded = tape["conditional"]
    discrepancy = float(np.max(abs(reread - recorded)))
    src.require(discrepancy < 1e-10, "changed slot gauge")
    delta = node[left] - node[right]
    stats["reversed_away_from_ties"] = int(
        ((delta * margin < 0) & (np.minimum(abs(delta), abs(margin)) > 1e-10)).sum()
    )
    report = dict(
        model=model,
        projection=full.PROJECTION,
        physics=physics,
        prior=check.RECEIPT,
        code=src.digest(Path(__file__)),
        prior_votes=direct,
        nodes=len(ids),
        slots=len(reread),
        slot_error=discrepancy,
        scans=len(size),
        pairs=len(left),
        triangles=int((size * (size - 1) * (size - 2) // 6).sum()),
        conditional=stats,
        usage=process(),
    )
    with (check.ROOT / "edges.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-sha", required=True)
    parser.add_argument("--model-sha", required=True)
    args = parser.parse_args()
    run(args.physics_sha, args.model_sha)
