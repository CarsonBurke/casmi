"""Compare width-matched random rivals before and after excluding the maximum raw score."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.v34 import slate_physics
from scripts.v35 import difficulty, provenance, slates
from scripts.v35 import difficulty_read as read

FIRST = "1bf92d3b9ef797b61a3b5cedcdf9011f95e06bdecd8925dcaa5020540a825303"


def alternatives(width, raw):
    """Exact chance of gap ≤1 for each intervention, with one exchangeable maximum."""
    require(
        width.ndim == raw.ndim == 1
        and (width >= 2).all()
        and width.sum() == len(raw)
        and np.isfinite(raw).all(),
        "wrong scan scores",
    )
    scan = np.repeat(np.arange(len(width)), width)
    take = width[scan] >= 4
    scores = np.rint(raw[take].astype(float) * 1000).astype(np.int64)
    require(len(scores) > 0, "no eligible scans")
    width = width[width >= 4].astype(np.int64)
    start = np.r_[0, width.cumsum()]
    # A uniquely clear winner has a gap strictly over one nat to every other draw.
    # In decreasing order these draws are always from the tail, including when
    # we have excluded the maximum. Outcomes do not depend on identity or order.
    ordered = scores[np.lexsort((-scores, scan[take]))]
    keep, uniform = difficulty.ambiguity_at_four(start, ordered)
    row = np.repeat(np.arange(len(width)), width)
    increasing = row * (int(np.ptp(ordered)) + 1002) - ordered
    weak = start[row + 1] - np.searchsorted(increasing, increasing + 1000, side="right")
    top, rivals = start[:-1], width - 1
    two = weak * (weak - 1) / 2
    result = dict(
        keep_four=keep,
        uniform_four=uniform,
        keep_three=1 - two[top] / (rivals * (rivals - 1) / 2),
        omit_three=1 - (np.add.reduceat(two, top) - two[top]) / (rivals * (rivals - 1) * (rivals - 2) / 6),
        keep_two=1 - weak[top] / rivals,
        omit_two=1 - (np.add.reduceat(weak, top) - weak[top]) / (rivals * (rivals - 1) / 2),
    )
    require(all(((v >= 0) & (v <= 1)).all() for v in result.values()), "invalid probabilities")
    return result


def scores(role, width):
    if role == "panel":
        path, sha = slates.domains.ROOT, slates.PHYSICS
    else:
        path = provenance.ROOT / role
        sha = provenance.FIT if role == "fit" else provenance.HELD
    meta = slate_physics.receipt(path, sha)

    def array(key):
        file = f"{key}.npy"
        return np.load(checked(path / file, meta["files"][file]), mmap_mode="r", allow_pickle=False)

    require(
        meta["forward"] == slate_physics.FORWARD
        and tuple(meta["global_channels"]) == slate_physics.GLOBAL
        and meta["allow_promotion"] is False,
        "changed physical likelihood",
    )
    if role != "panel":
        require(
            meta["role"] == role
            and meta["parent"] == provenance.HISTORICAL[role]
            and meta["schema"] == provenance.SCHEMA
            and np.array_equal(array("start"), np.r_[0, width.cumsum()]),
            "changed measurement or role",
        )
    return alternatives(width, array("global")[:, 0])


def means(values, mask=slice(None)):
    return {key: float(x[mask].mean()) for key, x in values.items()}


def run():
    first = json.loads(checked(read.DEST / "report.json", FIRST).read_bytes())
    require(
        first["source"] == [file_digest(Path(m.__file__)) for m in (difficulty, read)]
        and first["inputs"]["physics"] == slates.PHYSICS,
        "changed matching source or grid",
    )
    report = dict(
        parent=FIRST,
        source=file_digest(Path(__file__)),
        fit_grid=provenance.FIT,
        local_grid=provenance.HELD,
        label_free=True,
        allow_promotion=False,
    )
    fit, folds, _ = read.library(False)
    values = scores("fit", fit.width)
    report["fit"] = means(values)
    ref = fit.take((fit.width >= 4) & (folds != 4))
    ref_scores = {k: x[folds[fit.width >= 4] != 4] for k, x in values.items()}
    for name, role in (("local", "held"), ("panel", "panel")):
        scans = read.library(True)[0] if role == "held" else read.direct()[0]
        results = scores(role, scans.width)
        multi = scans.take(scans.width >= 4)
        dist, index = difficulty.nearest(ref.coordinates(), multi.coordinates(), dims=4)
        take = dist <= 1
        source = index[take]
        require(
            int(take.sum()) == first[name]["matches"]["with_peak_support"]["n"]
            and np.unique(source).size == first[name]["matches"]["with_peak_support"]["unique"],
            "different acquisition match",
        )
        report[name] = dict(
            all=means(results), matched=means(results, take), fit_matched=means(ref_scores, source)
        )
    return report


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    report.update(scope=scope.report(), usage=process())
    text = json.dumps(report, indent=2, allow_nan=False)
    with (read.DEST / "leader.json").open("x") as out:
        out.write(text + "\n")
    print(text)
