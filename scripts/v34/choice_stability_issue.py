"""Counterfactual support tests on signed pairs and whole Direct slates, without grades."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v34 import choice_stability as choice
from scripts.v34 import slate_inputs, slate_physics
from scripts.v34.slate_physics import digest, receipt, require

ROOT = Path("data/tmp/v34_choice_stability_20261211")
MODEL = slate_inputs.ROOT / "model"
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SCHEMA = "casmi.v34.slate-scores.v1"
ORDER = "conditional left minus right, ascending (scan, left row, right row) with left < right"


def archive():
    from scripts.v34 import calibration_geometry_transfer as previous

    axes, pairs = previous.archived()
    cache = previous.geometry.EdgeCache.compute(previous.issuer(), *axes)
    parity = previous.compare_direct(cache, pairs)
    counts = Counter()
    start = 0
    for n in np.diff(cache.boundaries):
        stop = start + n * (n - 1) // 2
        d = choice.unpack(n, cache.margins["conditional"][start:stop])
        counts.update(choice.diagnose(d, *choice.rank(d)))
        start = stop
    require(start == len(cache.left) and len(pairs) == 9212, "incomplete transfer replay")
    return dict(
        signed=previous.RECEIPT,
        geometry=digest(Path(previous.geometry.__file__)),
        replay=digest(Path(previous.__file__)),
        parity=parity,
        diagnostics=counts,
    )


def owner_matrices(edges, start, slot_off, slot_instance, scan_ids, rows, scan_owner):
    """Mean signed edges over acquisitions and restore slot order.

    Every observed acquisition on the pinned complete roster has exactly one
    row per slot. Validate this bijection before grouping. Scan IDs need not be
    contiguous within a query and graph row order need not equal slot order.
    """
    n = len(slot_off) - 1
    require(
        edges.ndim == 1
        and edges.dtype == np.float64
        and all(
            a.ndim == 1 and a.dtype == np.int64
            for a in (start, slot_off, slot_instance, scan_ids, rows, scan_owner)
        )
        and len(start) > 0
        and start[0] == slot_off[0] == 0
        and (np.diff(start) > 0).all()
        and start[-1] < n
        and slot_off[-1] == len(slot_instance) == len(rows) == len(scan_ids)
        and np.array_equal(np.sort(slot_instance), np.arange(len(rows)))
        and np.array_equal(np.unique(scan_ids), np.arange(len(scan_owner)))
        and (np.diff(scan_ids) >= 0).all()
        and (np.diff(rows)[np.diff(scan_ids) == 0] > 0).all(),
        "invalid acquisition grid",
    )
    width = np.bincount(scan_ids)
    first = width.cumsum() - width
    edge_off = np.r_[0, (width * (width - 1) // 2).cumsum()]
    require(edge_off[-1] == len(edges), "wrong edge count")
    for owner, (lo, hi) in enumerate(zip(start, np.r_[start[1:], n], strict=True)):
        size = hi - lo
        length = np.diff(slot_off[lo : hi + 1])
        require(length[0] > 0 and np.all(length == length[0]), "incomplete slate")
        index = slot_instance[slot_off[lo] : slot_off[hi]].reshape(size, -1)
        ids = scan_ids[index[0]]
        order = index[:, 0] - first[ids[0]]
        require(
            (scan_owner[ids] == owner).all()
            and (width[ids] == size).all()
            and ((order >= 0) & (order < size)).all()
            and np.array_equal(index, first[ids] + order[:, None])
            and np.all(rows[index] == rows[index[:, :1]]),
            "inconsistent scan or drawing order",
        )
        positions = edge_off[ids, None] + np.arange(size * (size - 1) // 2)
        d = choice.unpack(size, edges[positions].mean(0))
        yield slice(lo, hi), d[np.ix_(order, order)]


def project(edges, axes, formula, control):
    n = len(axes["slot_off"]) - 1
    require(formula.shape == control.shape == (n,), "wrong slot order")
    outputs = {name: np.empty(n) for name in ("bt", "strict_bt")}
    counts = Counter()
    error = 0.0
    for slots, d in owner_matrices(edges, **axes):
        scores, prefix = choice.rank(d)
        delta = abs(scores["ls"] - control[slots]).max()
        require(delta < 1e-11, "conditional control differs from signed edge means")
        error = max(error, float(delta))
        for name, out in outputs.items():
            out[slots] = scores[name]
        counts.update(choice.diagnose(d, scores, prefix, formula[slots]))
    require(all(np.isfinite(v).all() for v in outputs.values()), "invalid complete scores")
    return outputs, counts, error


def issue(model_sha, stage):
    model = receipt(MODEL, model_sha)
    meta = receipt(slate_inputs.ROOT, PROJECTION)
    evidence = receipt(slate_physics.ROOT, model["physics"])
    require(
        model["schema"] == SCHEMA
        and model["direction"] == "higher"
        and model["edge_order"] == ORDER
        and model["projection"] == evidence["projection"] == PROJECTION
        and model["slots"] == meta["slots"]
        and model["scored"] == meta["coverage"]["slots"] == 34615
        and meta["coverage"]["owners"] == 845
        and meta["schema"] == slate_inputs.SCHEMA
        and meta["transfer"] == slate_inputs.TRANSFER_SHA
        and model["calibration"] == physical.PACKAGE
        and model["forward"] == evidence["forward"] == physical.FORWARD
        and evidence["schema"] == slate_physics.SCHEMA
        and evidence["training"] == slate_physics.TRAINING
        and evidence["archive"] == slate_physics.ARCHIVE
        and all(v["allow_promotion"] is False for v in (model, meta, evidence)),
        "wrong signed model, orientation or roster",
    )

    def read(root, parent, name):
        filename = name + ".npy"
        path = slate_inputs.checked(root / filename, parent["files"][filename])
        return np.load(path, allow_pickle=False, mmap_mode="r")

    axes = {
        key: read(slate_inputs.ROOT, meta, key)
        for key in ("start", "slot_off", "slot_instance", "scan_ids", "rows", "scan_owner")
    }
    formula = read(slate_inputs.ROOT, meta, "formula_id")
    edges = read(MODEL, model, "edges")
    with np.load(slate_inputs.checked(MODEL / "scores.npz", model["predictions"]), allow_pickle=False) as f:
        control = f["conditional"]
    require(
        len(axes["start"]) == 845 and len(edges) == model["edges"] and control.shape == (34615,),
        "wrong signed dimensions",
    )
    outputs, counts, error = project(edges, axes, formula, control)
    path = stage / "scores.npz"
    np.savez(path, **outputs)
    return dict(
        schema=SCHEMA,
        projection=PROJECTION,
        model=model_sha,
        slots=meta["slots"],
        direction="higher",
        arms=list(outputs),
        allow_promotion=False,
        predictions=digest(path),
        conditional_max_error=error,
        diagnostics=counts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", action="store_true")
    mode.add_argument("--model-sha", help="Signed physical whole-slate model receipt SHA256")
    args = parser.parse_args()
    target = ROOT / ("archive" if args.archive else "model")
    ROOT.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=ROOT) as name:
        stage = Path(name)
        with Scope() as usage:
            report = archive() if args.archive else issue(args.model_sha, stage)
        report.update(
            code=digest(Path(__file__)),
            choice=digest(Path(choice.__file__)),
            usage=process(),
            scope=usage.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.rename(stage, target)
    print(json.dumps(dict(sha=digest(target / "receipt.json"), **report)))


if __name__ == "__main__":
    main()
