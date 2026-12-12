"""Rescore the locked physical balance arm on the independently repaired basis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_fit import digest
from scripts.v34 import slate_balance as sb
from scripts.v34 import slate_balance_fit as fit
from scripts.v34 import slate_model, slate_model_domains, slate_model_issue
from scripts.v34 import slate_physics_domains as domains
from scripts.v34.slate_physics import receipt

PARENT = "9d3dd71c79a04e4fc99902a2da2bbcf34698f9912257807133971dab2e32b500"
MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"
PHYSICS = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
OUTPUT = fit.ROOT / "domains"


def comparison(control, values, update, axes):
    active = (
        slate_model.aggregate(update[axes["scan_ids"]].astype(float), axes["slot_off"], axes["slot_instance"])
        > 0
    )
    require(
        np.isfinite(values).all() and np.array_equal(control[~active], values[~active]),
        "unaffected slot changed",
    )
    delta = np.abs(control[active] - values[active])
    return dict(
        active=int(active.sum()),
        changed=int((delta > 1e-11).sum()),
        mean_abs=float(delta.mean()) if delta.size else 0.0,
        max_abs=float(delta.max(initial=0)),
    )


def issue():
    original = receipt(fit.ROOT, PARENT)
    model = receipt(slate_model_domains.OUTPUT, MODEL)
    evidence = receipt(domains.ROOT, PHYSICS)
    d, slots = slate_model_issue.axes()
    require(
        model["parent"] == original["model"] == slate_model_domains.PARENT
        and model["projection"] == original["projection"] == evidence["projection"] == sb.PROJECTION
        and model["slots"] == original["slots"] == slots
        and model["physics"] == PHYSICS
        and evidence["schema"] == domains.SCHEMA
        and evidence["parent"] == original["physics"] == domains.PARENT
        and original["code"] == digest(Path(sb.__file__))
        and original["aggregation"] == digest(Path(slate_model.__file__))
        and original["temperature"] == sb.TEMPERATURE
        and original["frozen"] == fit.FROZEN,
        "changed absolute model or support",
    )
    issuer, beta = fit.frozen()
    axes = d["scan_ids"], d["slot_off"], d["slot_instance"]
    raw, z = sb.load_arrays(slate_model_domains.OUTPUT, model, "forward.npy", "basis.npy")
    expected = sb.readout(raw, z, issuer.beta, *axes, 1.0)
    corrected = sb.readout(raw, z, beta, *axes, original["multiplier"])
    with np.load(
        checked(slate_model_domains.OUTPUT / "scores.npz", model["predictions"]), allow_pickle=False
    ) as ref:
        require(np.array_equal(expected, ref["conditional"]), "different domain control")
    with np.load(checked(fit.ROOT / "scores.npz", original["predictions"]), allow_pickle=False) as ref:
        report = comparison(ref["balance"], corrected, np.asarray(evidence["domain_id"]) != 0, d)
    OUTPUT.mkdir()
    path = OUTPUT / "scores.npz"
    np.savez(path, balance=corrected)
    return dict(
        original,
        parent=PARENT,
        physics=PHYSICS,
        model=MODEL,
        update=report,
        code=digest(Path(__file__)),
        predictions=digest(path),
        conditional_max_error=0.0,
    )


if __name__ == "__main__":
    with Scope() as scope:
        result = issue()
    result.update(usage=process(), scope=scope.report())
    path = OUTPUT / "receipt.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps({"sha": digest(path), **result}))
