"""Read frozen cyclic connectivity scores and compare against identical anchors."""

import sys

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import cluster_issue as emit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def run(pin):
    spec = read_receipt(emit.ROOT / "issue.json", pin)
    proof = spec["binding"]
    require(
        proof == emit.binding(proof["spec"]["fit"])
        and not spec["allow_evaluation"]
        and not spec["allow_promotion"],
        "invalid issue",
    )
    arrays = vars(emit.io.load(emit.ROOT / "prices.npz", spec["sha256"]))
    require(set(arrays) == set(emit.source.PANELS) == set(spec["panels"]), "incomplete")
    menus = emit.source.axes()
    results = {}
    for role, z in arrays.items():
        if role in menus:
            menu = menus[role]
            pos, _ = emit.source.layout.data.axes(menu)
            data = grade.contest.products(role, menu, pos)
        else:
            native = emit.source.literal.incumbent(role)
            pos = native.positions
            data = grade.contest.native(role, native)
        require(spec["panels"][role] == emit.source.panel_identity(pos, data[-2]), "misaligned anchor")
        omitted = spec["excluded"][role]
        require(len(omitted) == int(role != "w1") and not z[:, omitted].any(), "unsupported ranking changed")
        require(np.abs(z[2] - (z[0] + z[1]) * 0.5).max() < 2.0e-5, "invalid composite")
        r = grade.measure(emit.recipe, role, z, pos, *data)
        print(role, r["ci"]["joint - base"], r["changes"]["joint"], flush=True)
        results[role] = r
    require(proof == emit.binding(proof["spec"]["fit"]), "drift")
    return results


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = run(sys.argv[1])
    emit.io.publish(
        emit.ROOT / "grade.json",
        scope,
        pin=sys.argv[1],
        code=[digest(x) for x in (__file__, grade.__file__, grade.contest.__file__)],
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
