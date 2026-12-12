"""Issue the source-neutral, frozen physical comparison over all Direct slots."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v34 import slate_inputs, slate_model, slate_physics
from scripts.v34.slate_physics import digest, receipt, require

PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SCHEMA = "casmi.v34.slate-scores.v1"
OUTPUT = slate_inputs.ROOT / "model"
CALIBRATION = Path("data/tmp/v34_issue_physical_20261211/conditional.json")


def axes():
    """Authenticate only the grid and aggregation indices. No acquisition or candidate metadata."""
    root = slate_inputs.ROOT
    meta = receipt(root, PROJECTION)
    require(
        meta["schema"] == slate_inputs.SCHEMA
        and meta["transfer"] == slate_inputs.TRANSFER_SHA
        and meta["allow_promotion"] is False,
        "wrong input support",
    )

    def get(name):
        path = slate_inputs.checked(root / name, meta["files"][name])
        return np.load(path, allow_pickle=False, mmap_mode="r")

    data = {k: get(f"{k}.npy") for k in ("scan_ids", "rows", "off", "slot_off", "slot_instance")}
    valid = np.diff(data["slot_off"]) > 0
    require(
        len(data["scan_ids"]) == meta["coverage"]["instances"]
        and len(valid) == meta["coverage"]["slots"]
        and valid.sum() == meta["coverage"]["slots_with_scans"],
        "wrong slot support",
    )
    return data, meta["slots"]


def predict(issuer, data, evidence):
    ids = data["scan_ids"]
    counts = np.unique(ids, return_counts=True)[1]
    pairs = counts * (counts - 1) // 2
    margins = np.empty(pairs.sum())
    raw, basis = slate_model.basis(
        issuer, ids, data["rows"], data["off"], evidence["obs"], evidence["global"], margins=margins
    )
    values = slate_model.readout(issuer, raw, basis)
    scores = {k: slate_model.aggregate(v, data["slot_off"], data["slot_instance"]) for k, v in values.items()}
    has_scans = np.diff(data["slot_off"]) > 0
    require(
        np.isfinite(margins).all()
        and all(np.isfinite(v[has_scans]).all() and np.isnan(v[~has_scans]).all() for v in scores.values()),
        "unexpected score support",
    )
    arrays = {"edges.npy": margins, "forward.npy": raw, "basis.npy": basis}
    census = {
        "scans": len(counts),
        "instances": len(ids),
        "edges": len(margins),
        "peaks": len(evidence["obs"]),
        "scored": int(has_scans.sum()),
        "empty": int((~has_scans).sum()),
    }
    return scores, arrays, census


def issue(physics_sha):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with Scope() as scope, TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        d, slots = axes()
        evidence = slate_physics.load(physics_sha, PROJECTION)
        issuer = physical.PhysicalIssuer.load(CALIBRATION)
        scores, arrays, census = predict(issuer, d, evidence)
        stage = Path(tmp) / "model"
        stage.mkdir()
        np.savez(stage / "scores.npz", **scores)
        for name, a in arrays.items():
            np.save(stage / name, a, allow_pickle=False)
        result = dict(
            schema=SCHEMA,
            projection=PROJECTION,
            physics=physics_sha,
            calibration=physical.PACKAGE,
            forward=physical.FORWARD,
            slots=slots,
            arms=list(scores),
            direction="higher",
            allow_promotion=False,
            aggregation="All scans mean, complete graph signed sum divided by n including zero self",
            edge_order="conditional left minus right, ascending (scan, left row, right row) with left < right",
            code=digest(Path(__file__)),
            sources={
                Path(module.__file__).name: digest(Path(module.__file__))
                for module in (physical, slate_inputs, slate_model, slate_physics)
            },
            files={name: digest(stage / name) for name in arrays},
            predictions=digest(stage / "scores.npz"),
            **census,
        )
        result.update(usage=process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        os.rename(stage, OUTPUT)
    print(json.dumps({"sha": digest(OUTPUT / "receipt.json"), **result}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-sha", required=True, help="Authenticated full-grid receipt SHA-256")
    issue(parser.parse_args().physics_sha)
