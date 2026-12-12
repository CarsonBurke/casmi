"""Post-issue grade of localized charge, chemical subsets and same-support competitors."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import charge_flux_prices as issued
from scripts.discovery import deployment_repeat_grade as populations
from scripts.discovery import observed_innovation_grade as roster
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import trajectory_shift_grade as controls
from scripts.discovery import trajectory_shift_probe_grade as probe
from scripts.discovery.refit_model_data import digest, require, sha


def summarize(rows, losses, cell):
    result = matched.common.summarize({**rows, "paired": rows["scalar"]}, cell)
    del result["scores"]["paired"]
    hit = cell & rows["scalar"]["match"]
    for k, (s, f) in losses.items():
        item = result["scores"][k]
        if hit.any():
            item.update(structure=float(s[hit].mean()), formula=float(f[hit].mean()))
    return result


def grade(role, pin):
    require(role in controls.PREVIOUS, "invalid grade role")
    values, proof = issued.load(pin)
    active = values.pop(role)
    del values
    menus, prices, owners = active
    path = issued.anchor.prior.ROOT / (role + "_grade.json")
    require(
        path.absolute() == path.resolve() and digest(path) == controls.PREVIOUS[role], "reference changed"
    )
    ref = json.loads(path.read_bytes())
    require(
        ref["owner"] == owners
        and ref["grade_pin"] == issued.anchor.ANCHOR
        and ref["raw"] == issued.anchor.CONTROL,
        "changed original exposure",
    )
    classes, labels, heavy, _ = roster.orders(role, active)
    rows, slots, losses = {}, {}, {}
    for p, m in menus.items():
        slots[p] = matched.ladder.target_slots(m, labels)
        rows[p] = matched.common.outcomes(prices[p], m, slots[p])
        losses[p] = matched.audit.costs(m, prices[p], slots[p], rows[p])
    raw = {p + "." + k: row["rr"] for p, data in rows.items() for k, row in data.items()}
    points, contrasts = matched.common.intervals(role, labels.family, labels.cells, raw, issued.COMPARISONS)
    require(
        all(abs(points[p + ".scalar"] - ref["prices"][p + ".scalar"]) < 1e-12 for p in menus),
        "scalar rank drift",
    )
    strata = populations.strata(labels)
    details = {
        name: {p: summarize(data, losses[p], cell) for p, data in rows.items()}
        for name, cell in strata.items()
    }
    conditional = {
        p: matched.objective.intervals(labels.family, data["scalar"]["match"], losses[p], issued.PAIRS)
        for p, data in rows.items()
    }
    # The formula is supplied only to the grader. Include every live candidate
    # with identical physical support in the answer's inventory, excluding self.
    m = menus["products"]
    t = slots["products"]
    clear = labels.cells["outside" if role == "history" else "train_and_v13_clear"]
    masks = probe.questions(m, t, classes, np.empty(0, dtype=np.int64), clear, heavy)
    subset = {k: masks[k] for k in ("formula", "same", "different", "same_clear", "same_heavy")}
    subset["same_oxygen"] = masks["same"] & strata["oxygen_rich"][:, None]
    subset["same_tims"] = masks["same"] & strata["tims"][:, None]
    transfer = probe.grade(m, prices["products"], subset, t, labels.family, pairs=issued.PAIRS)
    for k, z in transfer["group"]["formula"]["scores"].items():
        require(
            abs(z["nll"] * transfer["group"]["formula"]["n"] - losses["products"][k][0].sum()) < 1e-8,
            "inconsistent conditional likelihood",
        )
    return dict(
        role=role,
        pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        reference=controls.PREVIOUS[role],
        owners=owners,
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        prices=points,
        contrasts=contrasts,
        details=details,
        conditional=conditional,
        transfer=transfer,
        draws=8192,
        allow_promotion=False,
        program=digest(__file__),
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                issued,
                roster,
                roster.support,
                populations,
                matched,
                controls,
                probe,
                matched.common,
                matched.audit,
                matched.objective,
                matched.ladder,
                matched.judge,
                matched.round_grade,
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(controls.PREVIOUS))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = grade(args.role, args.pin)
    report.update(scope=scope.report(), usage=usage.process())
    path = issued.ROOT / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["prices"], report["scope"], report["usage"])
