"""Project the frozen response-balance correction onto complete observed slates.

The only per-key inputs are scan membership and the existing centered physical
basis. Never read challenger nominations, incumbent scores or source features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v33.physical_correction_fit import digest
from scripts.v34 import slate_balance_fit as fit
from scripts.v34 import slate_inputs, slate_model, slate_physics

PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
TEMPERATURE = "f20f6b312d37573e7766cc51032329c7e526c3f0fc95c448282cd22690f588dd"
SCHEMA = "casmi.v34.slate-scores.v1"
MODEL = slate_inputs.ROOT / "model"


def readout(raw, basis, beta, scan_ids, slot_off, slot_instance, multiplier):
    """Apply the scalar after acquisition averaging to preserve unscaled ordering."""
    n = len(raw)
    require(
        n > 0
        and raw.shape == (n,)
        and basis.shape == (n, len(beta))
        and beta.ndim == 1
        and raw.dtype == basis.dtype == beta.dtype == np.float64
        and scan_ids.dtype == np.int64
        and scan_ids.shape == (n,)
        and scan_ids[0] >= 0
        and (np.diff(scan_ids) >= 0).all()
        and np.isfinite(multiplier)
        and multiplier > 0,
        "invalid projection inputs",
    )
    values = raw + basis @ beta
    start = np.r_[0, np.flatnonzero(np.diff(scan_ids)) + 1]
    # Every scan's signed row sums must cancel, independently of scan offsets.
    require(
        np.isfinite(values).all()
        and np.all(
            np.abs(np.add.reduceat(values, start))
            <= 1e-11 * np.maximum(1.0, np.add.reduceat(np.abs(values), start))
        ),
        "uncentered or nonfinite physical potential",
    )
    scores = multiplier * slate_model.aggregate(values, slot_off, slot_instance)
    present = np.diff(slot_off) > 0
    require(np.isfinite(scores[present]).all() and np.isnan(scores[~present]).all(), "bad score support")
    return scores


def load_arrays(root, receipt, *names):
    return [
        np.load(checked(root / name, receipt["files"][name]), mmap_mode="r", allow_pickle=False)
        for name in names
    ]


def issue(model_sha):
    model = slate_physics.receipt(MODEL, model_sha)
    require(model["projection"] == PROJECTION, "wrong development projection")
    projection = slate_physics.receipt(slate_inputs.ROOT, PROJECTION)
    evidence = slate_physics.receipt(slate_physics.ROOT, model["physics"])
    temperature = json.loads(checked(fit.ROOT / "temperature.json", TEMPERATURE).read_bytes())
    require(
        model["schema"] == SCHEMA
        and model["calibration"] == temperature["calibration"] == physical.PACKAGE
        and model["direction"] == "higher"
        and model["slots"] == projection["slots"]
        and projection["schema"] == slate_inputs.SCHEMA
        and projection["transfer"] == slate_inputs.TRANSFER_SHA
        and projection["coverage"]["slots"] == 34_615
        and projection["coverage"]["owners"] == 845
        and evidence["schema"] == slate_physics.SCHEMA
        and evidence["projection"] == model["projection"]
        and evidence["forward"] == model["forward"] == physical.FORWARD
        and evidence["training"] == slate_physics.TRAINING
        and evidence["archive"] == slate_physics.ARCHIVE
        and temperature["code"] == digest(Path(fit.__file__))
        and temperature["balance"] == fit.FROZEN
        and all(x["allow_promotion"] is False for x in (temperature, model, projection, evidence)),
        "changed roster, model or calibration",
    )
    issuer, beta = fit.frozen()
    raw, basis = load_arrays(MODEL, model, "forward.npy", "basis.npy")
    axes = load_arrays(slate_inputs.ROOT, projection, "scan_ids.npy", "slot_off.npy", "slot_instance.npy")
    require(
        len(raw) == evidence["instances"] == projection["coverage"]["instances"] and len(axes[1]) == 34_616,
        "changed slot or acquisition count",
    )
    # Same coordinate order and acquisition averaging as the authenticated control.
    ordinary = readout(raw, basis, issuer.beta, *axes, 1.0)
    with np.load(checked(MODEL / "scores.npz", model["predictions"]), allow_pickle=False) as reference:
        expected = reference["conditional"]
    require(
        expected.shape == ordinary.shape
        and np.allclose(expected, ordinary, atol=1e-11, rtol=0, equal_nan=True),
        "conditional reconstruction mismatch",
    )
    scores = readout(raw, basis, beta, *axes, temperature["multiplier"])
    path = fit.ROOT / "scores.npz"
    with path.open("xb") as f:
        np.savez(f, balance=scores)
    return dict(
        schema=SCHEMA,
        code=digest(Path(__file__)),
        aggregation=digest(Path(slate_model.__file__)),
        projection=model["projection"],
        physics=model["physics"],
        slots=projection["slots"],
        model=model_sha,
        temperature=TEMPERATURE,
        multiplier=temperature["multiplier"],
        frozen=fit.FROZEN,
        direction="higher",
        allow_promotion=False,
        arms=["balance"],
        scored=int(np.isfinite(scores).sum()),
        conditional_max_error=float(np.nanmax(np.abs(ordinary - expected))),
        predictions=digest(path),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-sha", required=True, help="SHA-256 of the registered slate model receipt")
    args = parser.parse_args()
    with Scope() as scope:
        result = issue(args.model_sha)
    result.update(usage=process(), scope=scope.report())
    path = fit.ROOT / "receipt.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps({"sha": digest(path), **result}))
