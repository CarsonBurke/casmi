"""One pass for original unary scores and an update only on changed instruments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_fit import digest
from scripts.v34 import slate_balance as sb
from scripts.v34 import slate_balance_domains as patch
from scripts.v34 import slate_model, slate_model_issue, slate_physics
from scripts.v34 import slate_physics_domains as domains
from scripts.v34 import slate_unary as unary
from scripts.v34 import slate_unary_fit as fit

MODEL = "fd35dd07ea0f11a9cc42c0e4be70bf5cd8ca99ed7a67191a043e3e0151fd9bef"


def project(d, tape, weights, previous=None, changed=None):
    """Update all candidates of a changed scan, then use the original slot map."""
    ids = d["scan_ids"]
    if previous is None:
        require(changed is None, "changed mask without parent")
        rows = np.arange(len(ids))
        values = np.empty(len(ids))
    else:
        require(
            previous.shape == ids.shape
            and changed is not None
            and changed.dtype == np.bool_
            and np.array_equal(np.unique(ids), np.arange(len(changed))),
            "wrong domain update",
        )
        rows = np.flatnonzero(changed[ids])
        values = previous.copy()
    values[rows] = unary.score(tape["obs"], tape["global"], d["off"], rows, weights)
    scores = slate_model.aggregate(unary.centered(values, ids), d["slot_off"], d["slot_instance"])
    require(np.isfinite(scores).all(), "unavailable unary key")
    return scores, values


def issue():
    model = json.loads(checked(fit.MODEL, MODEL).read_bytes())
    require(
        model["schema"] == "casmi.v34.slate-unary.v1"
        and model["scorer"] == digest(Path(unary.__file__))
        and model["training"]["forward"] == slate_physics.FORWARD
        and model["allow_promotion"] is False,
        "changed unary fit",
    )
    d, slots = slate_model_issue.axes()
    weights = np.asarray(model["weights"], dtype=float)
    scores, absolute = project(d, slate_physics.load(domains.PARENT, sb.PROJECTION), weights)
    changed = np.asarray(slate_physics.receipt(domains.ROOT, patch.PHYSICS)["domain_id"]) != 0
    revised, _ = project(d, domains.load(patch.PHYSICS, sb.PROJECTION), weights, absolute, changed)
    update = patch.comparison(scores, revised, changed, d)
    common = dict(
        schema=sb.SCHEMA,
        projection=sb.PROJECTION,
        frozen=MODEL,
        code=digest(Path(__file__)),
        scorer=model["scorer"],
        direction="higher",
        slots=slots,
        arms=["unary"],
        scored=len(scores),
        allow_promotion=False,
    )
    return common, scores, revised, update


def write(folder, result, values):
    path = folder / "scores.npz"
    with path.open("xb") as f:
        np.savez(f, unary=values)
    receipt = folder / "receipt.json"
    with receipt.open("x") as f:
        json.dump(dict(result, predictions=digest(path)), f, allow_nan=False, indent=2)
        f.write("\n")
    return digest(receipt)


if __name__ == "__main__":
    with Scope() as scope:
        common, scores, updated, update = issue()
    common.update(usage=process(), scope=scope.report())
    original = write(fit.ROOT, dict(common, physics=domains.PARENT), scores)
    folder = fit.ROOT / "domains"
    folder.mkdir()
    corrected = write(folder, dict(common, physics=patch.PHYSICS, parent=original, update=update), updated)
    print(json.dumps(dict(original=original, corrected=corrected, update=update, **common)))
