"""Verify portable conditional prices against the earlier two independent releases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from casmi import usage
from casmi.inverse import conditional_native as portable
from scripts.discovery import prospective_native_grade as grade
from scripts.discovery import prospective_native_issue as issue
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_regate_20261212")


def verify(role):
    require(role in grade.PINS, "invalid diagnostic role")
    doc = grade.check(issue.ROOT / (role + "_issue.json"), grade.PINS[role])
    x = issue.supports(role, issue.rank.open_all(role, *issue.previous.PINS[role]))
    require(json.loads(json.dumps(issue.proof(role, x))) == doc["proof"], "changed inputs")
    require(x.details["agreement"]["coeff"] == portable.NATIVE, "wrong native coefficient")
    sizes = {}
    for arm, prices in x.prices.items():
        m = x.menu
        delta = prices - m.scores
        sizes[arm] = {}
        for key, mode in (("unchanged", "unchanged"), ("native.half", "half"), ("native.cross", "cross")):
            start = perf_counter()
            values = portable.price(m.groups, m.native, m.scores, delta, mode)
            sizes[arm][mode] = perf_counter() - start
            require(issue.digest(values) == doc["prices"][arm][key], "portable intervention drift")
    return dict(
        role=role,
        pin=grade.PINS[role],
        portable=sha(portable.__file__),
        code=sha(__file__),
        timings=sizes,
        offers=int((x.menu.sid >= 0).sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.PINS)
    role = parser.parse_args().role
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / (role + "_parity.json")
    require(not dest.exists(), "existing result")
    with usage.Scope() as scope:
        result = verify(role)
    result.update(**issue.control.BOUNDS, process=usage.process(), scope=scope.report())
    with dest.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sha(dest), result)
