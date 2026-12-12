"""Paired FIT validation, including forced insertion and natural prefixes."""

import sys

import numpy as np

from casmi import usage
from scripts.discovery import cluster_validate as target
from scripts.discovery import detector_grade as grade

OLD = "fb0f3538e00eb0a669209ac7882c0a4c7e50f4a2ee129362b900d178783986d3"


def run(pin):
    root = target.issue.ROOT
    io = target.issue.io
    doc = target.read_receipt(root / "held.json", pin)
    target.require(
        not doc["allow_evaluation"]
        and doc["fit"] == target.FIT
        and doc["programs"] == target.PIN
        and doc["code"] == target.ext.build.digest(target.__file__),
        "wrong model",
    )
    scores = io.load(root / "held.npz", doc["payload"]).scores
    _, old = grade.read(OLD)
    names = ["cycles", "tree"]
    tape = np.stack((scores, old["held"][-1]))
    result = grade.held(tape, names)
    for cell, x in result.items():
        print(cell, x["mean"]["rr"], x["mean"]["stable"], x["vs_donor"]["cycles"])
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run(sys.argv[1])
    target.issue.io.publish(
        target.issue.ROOT / "held_grade.json",
        scope,
        report=report,
        old=OLD,
        receipt=sys.argv[1],
        allow_evaluation=False,
    )
