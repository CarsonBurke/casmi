"""Verify 9,212 instrument-corrected margins directly in the full-slate graph."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.usage import process
from scripts.v34 import calibration_geometry_full as full
from scripts.v34 import domain_transfer_issue as issue
from scripts.v34 import slate_physics as src
from scripts.v34.calibration_geometry_edges import positions
from scripts.v34.domain_transfer_issue import checked, digest, receipt, require

MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"
ISSUE = "e74ffffacfc61de3c07cc17403ef3fc29eba8b1f47eb25b4374cdd7e7294bff7"


def parity(boundaries, endpoints, centered, margins, expected):
    """Raw scores use a per-acquisition offset. Calibrated scores require directed edges."""
    width = np.diff(boundaries)
    require(
        boundaries[0] == 0
        and (width > 0).all()
        and centered.shape == (boundaries[-1],)
        and margins.shape == (int((width * (width - 1) // 2).sum()),)
        and centered.dtype == margins.dtype == np.float64,
        "invalid physical roster",
    )
    index, sign = positions(boundaries, endpoints)
    a, b = endpoints.T
    out = {}
    for arm, values in (("raw", centered[a] - centered[b]), ("conditional", margins[index] * sign)):
        target = expected[arm]
        require(values.shape == target.shape, "vote count mismatch")
        err = np.abs(values - target)
        changed = np.sign(values) != np.sign(target)
        require(np.all(err < 1e-10), "direct control mismatch")
        out[arm] = dict(
            votes=len(err),
            max_abs=float(err.max(initial=0)),
            signs=int(changed.sum()),
            exact_ties=int((target == 0).sum()),
            changed_max=float(abs(target[changed]).max(initial=0)),
        )
    return out


def run():
    folder = full.ROOT / "model_domains"
    meta = receipt(folder, MODEL)
    signed = receipt(issue.OUT, ISSUE)
    require(
        meta["projection"] == full.PROJECTION
        and meta["physics"] == signed["grid"] == issue.GRID_SHA
        and meta["calibration"] == signed["package"] == issue.physical.PACKAGE
        and meta["forward"] == issue.physical.FORWARD
        and not meta["allow_promotion"]
        and meta["edge_order"]
        == "conditional left minus right, ascending (scan, left row, right row) with left < right",
        "wrong slate contract",
    )

    def array(name):
        return np.load(checked(folder / name, meta["files"][name]), mmap_mode="r", allow_pickle=False)

    fields = ("scan_ids", "rows", "off", "reuse")
    arrays = dict(zip(fields, full.axes(*fields), strict=True))
    old = src._arrays(issue.VOTES, receipt(issue.VOTES, signed["transfer"]), fields[:3])
    _, slots = src.plan(arrays, old)
    ids = arrays["scan_ids"]
    boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    require(len(slots) == 9212 and len(ids) == 84107 and len(boundaries) == 2054, "different projection")
    with np.load(checked(issue.OUT / "signed.npz", signed["predictions"]), allow_pickle=False) as f:
        summary = parity(boundaries, slots, array("forward.npy"), array("edges.npy"), f)
    return dict(votes=summary, issue=ISSUE, model=MODEL, code=digest(Path(__file__)), usage=process())


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
