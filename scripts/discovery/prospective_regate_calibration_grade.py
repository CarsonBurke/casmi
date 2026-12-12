"""Confirm FIT-selected relative scales under the preregistered exposed deployment guard."""

from __future__ import annotations

import argparse
import json

from casmi import usage
from scripts.discovery import prospective_regate_calibration as transfer
from scripts.discovery import prospective_regate_grade as judge
from scripts.discovery import prospective_regate_issue as issue
from scripts.discovery.prospective_frame import require, sha
from scripts.discovery.prospective_regate_concentration import GRADES

PIN = "4c2a88b13822bc24d2d30020a4cbcfbf7986e1be064de6df1c518ba0ca0275d2"


def grade(role):
    cfg = transfer.contract()
    record = transfer.calibration.read(transfer.FILE, PIN)
    require(cfg == record["binding"] and set(record["roles"]) == set(GRADES), "changed transport definition")
    arrays = issue.inputs()
    require(transfer.describe(arrays, role, cfg) == record["roles"][role], "changed paid decisions")
    prior = transfer.calibration.read(issue.ROOT / (role + "_grade.json"), GRADES[role])
    require(
        prior["pin"] == transfer.BASE and prior["script"] == sha(judge.__file__), "changed original judge"
    )
    labels, targets, _ = judge.attach(role, arrays)
    pairs = [
        (k + "." + arm, k + "." + ref)
        for k in transfer.OFFSETS
        for arm in cfg["models"]
        for ref in ("unchanged", "half")
    ]
    result = judge.evaluate(
        role,
        labels,
        dict(targets, **{k: targets["balanced"] for k in transfer.OFFSETS}),
        transfer.matrices(arrays, role, cfg),
        pairs,
    )
    for offset in transfer.OFFSETS:
        for ref in ("unchanged", "half"):
            require(
                abs(result["rr"][offset + "." + ref] - prior["rr"][f"balanced.like.{offset}.{ref}"]) < 1e-12,
                "lost original comparison",
            )
    return dict(role=role, issue=PIN, script=sha(__file__), anchor=GRADES[role], **result, **issue.BOUNDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=issue.ROLES)
    role = parser.parse_args().role
    path = issue.ROOT / (role + "_transfer.json")
    require(not path.exists(), "existing verdict")
    with usage.Scope() as scope:
        result = grade(role)
    result.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(sha(path), result["rr"], result["process"])
