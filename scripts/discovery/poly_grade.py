"""Paired assay of normalized percolation emissions, after receiving the sealed scores."""

import sys

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import atom_dynamic_grade as dynamic
from scripts.discovery import poly_issue as emit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def measure(pin):
    receipt = read_receipt(emit.ROOT / "issue.json", pin)
    spec = receipt["binding"]
    require(
        spec == emit.binding(spec["spec"]["fit"])
        and not receipt["allow_evaluation"]
        and not receipt["allow_promotion"],
        "invalid percolation issue",
    )
    scores = vars(emit.io.load(emit.ROOT / "prices.npz", receipt["sha256"]))
    require(set(scores) == set(receipt["panels"]) == set(emit.source.PANELS), "incomplete results")
    menus = emit.source.axes()
    out = {}
    for role, z in scores.items():
        if role in menus:
            menu = menus[role]
            pos, _ = emit.source.layout.data.axes(menu)
            result = grade.contest.products(role, menu, pos)
            if role == "w1":
                result[3]["O4_no_N"] = dynamic.oxygen_group(menu.owners)
        else:
            raw = emit.literal.incumbent(role)
            pos = raw.positions
            result = grade.contest.native(role, raw)
        require(receipt["panels"][role] == emit.source.panel_identity(pos, result[-2]), "axis mismatch")
        require(np.max(np.abs(z[2] - (z[0] + z[1]) * 0.5)) < 2.0e-5, "unexpected composite")
        report = grade.measure(emit.recipe, role, z, pos, *result)
        rows = pos >= 0
        # Remove the unidentifiable constant offset of each question.
        diff = (z[5] - z[6]) * rows
        diff -= diff.sum(1, keepdims=True) / rows.sum(1, keepdims=True).clip(min=1)
        report["tree_rms"] = float(np.sqrt(np.mean(diff[rows] ** 2)))
        print(role, report["ci"]["joint - base"], report["tree_rms"], flush=True)
        out[role] = report
    require(spec == emit.binding(spec["spec"]["fit"]), "model source drift")
    return out


if __name__ == "__main__":
    code = [digest(m) for m in (__file__, grade.__file__, dynamic.__file__, grade.contest.__file__)]
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = measure(sys.argv[1])
    emit.io.publish(
        emit.ROOT / "grade.json",
        scope,
        pin=sys.argv[1],
        code=code,
        semantics=dict(zip(emit.source.names(emit.recipe), emit.UPDATES, strict=True)),
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
