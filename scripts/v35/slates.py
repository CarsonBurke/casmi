"""Authenticated all-scan V35 choice inputs and grading-compatible prediction export."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_physics as tape
from scripts.v34 import slate_physics_domains as domains
from scripts.v34.slate_physics import digest, receipt, require

ROOT = Path("data/tmp/v35_slate_20261211")
FIT = Path("data/tmp/v35_choices_20261211")
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
PHYSICS = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"
SCHEMA = "casmi.v34.slate-scores.v1"
ARMS = ("unary", "pooled", "full", "context")
SCANS, INSTANCES, PEAKS, SLOTS = 2053, 84107, 3245385, 34615


def boundaries(ids, rows, off):
    """Require scan-major, unique graph rows with identical ion counts inside each acquisition."""
    require(
        ids.ndim == 1
        and ids.size
        and rows.shape == ids.shape
        and off.shape == (len(ids) + 1,)
        and ids.dtype == rows.dtype == off.dtype == np.int64,
        "wrong physical axes",
    )
    length = np.diff(off)
    same = ids[1:] == ids[:-1]
    require(
        ids[0] == off[0] == 0
        and (rows >= 0).all()
        and (same | (np.diff(ids) == 1)).all()
        and (~same | ((np.diff(rows) > 0) & (np.diff(length) == 0))).all()
        and ((length >= 0) & (length <= 48)).all(),
        "missing scan, repeated drawing or altered peak support",
    )
    return np.r_[0, np.flatnonzero(~same) + 1, len(ids)]


def layout():
    """Read the grid indices only. Do not load any acquisition metadata, roles or answers."""
    meta = receipt(grid.ROOT, PROJECTION)
    require(meta["schema"] == grid.SCHEMA and meta["allow_promotion"] is False, "unexpected Direct input")

    def array(name):
        filename = name + ".npy"
        path = grid.checked(grid.ROOT / filename, meta["files"][filename])
        return np.load(path, mmap_mode="c", allow_pickle=False)

    ids, rows, off = map(array, ("scan_ids", "rows", "off"))
    start = boundaries(ids, rows, off)
    require(
        len(start) == SCANS + 1
        and start[-1] == INSTANCES
        and off[-1] == PEAKS
        and meta["coverage"]["slots_with_scans"] == SLOTS,
        "partial slate",
    )
    return start, off, meta


def transfer():
    """Four model-facing arrays only. Copy-on-write mappings are safe torch inputs."""
    start, off, _ = layout()
    meta = receipt(domains.ROOT, PHYSICS)
    require(
        meta["schema"] == domains.SCHEMA
        and meta["parent"] == domains.PARENT
        and meta["mapper"] == domains.MAPPER
        and meta["projection"] == PROJECTION
        and meta["training"] == tape.TRAINING
        and meta["forward"] == tape.FORWARD
        and tuple(meta["obs_channels"]) == tape.OBS
        and tuple(meta["global_channels"]) == tape.GLOBAL
        and np.bincount(meta["domain_id"]).tolist() == [1315, 330, 408]
        and meta["allow_promotion"] is False,
        "unexpected Fold A domain projection",
    )
    arrays = {"start": start, "ion_off": off}
    for name, shape in (("obs", (PEAKS, 16)), ("global", (INSTANCES, 4))):
        filename = name + ".npy"
        path = grid.checked(domains.ROOT / filename, meta["files"][filename])
        a = np.load(path, mmap_mode="c", allow_pickle=False)
        require(
            a.dtype == np.float32 and a.shape == shape and a.flags.c_contiguous,
            "wrong evidence shape or dtype",
        )
        arrays[name] = a
    return arrays


def fit_receipt(fit_sha):
    fit = receipt(FIT, fit_sha)
    require(
        fit["schema"] == "casmi.v35.fit.v1"
        and fit["role"] == "fit"
        and fit["allow_promotion"] is False
        and tuple(fit["arms"]) == ARMS
        and digest(FIT / "weights.pt") == fit["weights"],
        "unexpected fitted role, menu or weights",
    )
    return fit


def assignment():
    _, _, meta = layout()
    model = receipt(grid.ROOT / "model_domains", MODEL)
    require(
        model["slots"] == meta["slots"]
        and model["physics"] == PHYSICS
        and model["projection"] == PROJECTION
        and model["forward"] == tape.FORWARD
        and model["allow_promotion"] is False
        and model["schema"] == SCHEMA
        and model["direction"] == "higher",
        "incompatible corrected control",
    )
    off, order = (
        np.load(grid.checked(grid.ROOT / name, meta["files"][name]), allow_pickle=False)
        for name in ("slot_off.npy", "slot_instance.npy")
    )
    require(
        len(off) == SLOTS + 1
        and len(order) == INSTANCES
        and off[0] == 0
        and off[-1] == INSTANCES
        and (np.diff(off) > 0).all()
        and off.dtype == order.dtype == np.int64
        and (order >= 0).all()
        and (order < INSTANCES).all()
        and (np.bincount(order, minlength=INSTANCES) == 1).all(),
        "incomplete slot coverage",
    )
    return off, order, meta["slots"]


def means(scores, off, order):
    """All acquisitions receive equal weight, including acquisitions with no selected ions."""
    require(set(scores) == set(ARMS), "incomplete or unexpected neural menu")
    count = np.diff(off)
    out = {}
    for name in ARMS:
        x = scores[name]
        require(
            isinstance(x, np.ndarray)
            and x.dtype == np.float64
            and x.shape == order.shape
            and np.isfinite(x).all(),
            f"invalid scores for {name}",
        )
        out[name] = np.add.reduceat(x[order], off[:-1]) / count
        require(np.isfinite(out[name]).all(), "invalid aggregate")
    return out


def issue(scores: dict[str, np.ndarray], fit_sha: str) -> str:
    """Publish the four frozen score vectors together. Return the receipt SHA-256."""
    if ROOT.exists():
        raise FileExistsError(ROOT)
    fit = fit_receipt(fit_sha)
    off, order, slots = assignment()
    aggregated = means(scores, off, order)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        np.savez(stage / "scores.npz", **aggregated)
        result = dict(
            schema=SCHEMA,
            projection=PROJECTION,
            physics=PHYSICS,
            model=MODEL,
            forward=tape.FORWARD,
            fit=fit_sha,
            fit_role=fit["role"],
            weights=fit["weights"],
            slots=slots,
            arms=list(ARMS),
            direction="higher",
            allow_promotion=False,
            code=digest(Path(__file__)),
            aggregation="Arithmetic mean of every acquisition in each Direct slot",
            scans=SCANS,
            instances=INSTANCES,
            peaks=PEAKS,
            scored=SLOTS,
            empty=0,
            predictions=digest(stage / "scores.npz"),
        )
        (stage / "receipt.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        sha = digest(stage / "receipt.json")
        os.rename(stage, ROOT)
    return sha


def verify():
    """Read-only control replay. The corrected raw control subtracts a scan-specific offset."""
    x = transfer()
    off, order, _ = assignment()
    lengths = np.diff(x["start"])
    raw = x["global"][:, 0].astype(np.float64)
    centered = raw - np.repeat(np.add.reduceat(raw, x["start"][:-1]) / lengths, lengths)
    got = means(dict.fromkeys(ARMS, centered), off, order)["unary"]
    control = grid.ROOT / "model_domains"
    with np.load(
        grid.checked(control / "scores.npz", receipt(control, MODEL)["predictions"]), allow_pickle=False
    ) as f:
        expected = f["raw"]
    np.testing.assert_allclose(got, expected, atol=1e-11, rtol=0)
    return dict(
        scans=len(lengths),
        slots=len(got),
        instances=len(raw),
        peaks=len(x["obs"]),
        empty=int((np.diff(x["ion_off"][x["start"]]) == 0).sum()),
        max_error=float(np.max(np.abs(got - expected))),
    )


if __name__ == "__main__":
    from casmi.usage import Scope, process

    with Scope() as usage:
        print(verify(), process())
    print(usage.report())
