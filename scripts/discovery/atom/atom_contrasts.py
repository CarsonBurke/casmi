"""Family-paired comparisons of complete sealed graph-reader tapes."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require


def compare(role, panels, first):
    menu = panels[first][role][0]
    ref = grade.historical(menu) if role == "w1" else grade.product(menu)
    group = menu.groups if ref.member is None else 2 * menu.groups + ref.member
    values = {}
    pairs = []
    for run, tape in panels.items():
        m, z, valid = tape[role]
        require(menu.identity() == m.identity() and np.array_equal(menu.valid, valid), "unmatched axes")
        for arm in ("ion", "joint"):
            v = z[arm]
            x = grade.reprice(group, ref.scores, 0.25 * v.astype(np.float64), valid)
            for suffix, score in (("", v), ("_added", x)):
                values[run + "_" + arm + suffix] = grade.outcomes(ref, menu.groups, score, valid)["rr"]
        values[run + "_local"] = 0.5 + 0.5 * (values[run + "_joint"] - values[run + "_ion"])
        if run != first:
            pairs.extend(
                (first + "_" + k, run + "_" + k)
                for k in ("ion", "joint", "ion_added", "joint_added", "local")
            )
    points, ci = common.intervals("history" if role == "w1" else role, ref.family, ref.cells, values, pairs)
    for run in panels:
        previous = json.loads((issue.directory(run) / "grade.json").read_bytes())
        for term in ("joint", "ion"):
            old = previous["reports"][role]["points"]
            for k, suffix in (("", ""), ("_added", ".0.25")):
                require(
                    abs(points[run + "_" + term + k] - old["all." + term + suffix]) < 1e-12, "different grade"
                )
    # Map the signed local increment back from the bounded bootstrap coordinate.
    for name, fields in ci.items():
        if name.endswith("_local"):
            for key, value in fields.items():
                fields[key] = (np.asarray(value) * 2).tolist()
    return ci


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pins", nargs="+")
    args = parser.parse_args()
    pins = dict(p.split("=") for p in args.pins)
    first = next(iter(pins))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        panels = {run: issue.load(run, pin) for run, pin in pins.items()}
        report = {role: compare(role, panels, first) for role in issue.inputs.ROLES}
    label = "paired_" + "_".join(list(pins)[1:]) + ".json"
    issue.inputs.archive.publish(
        issue.directory(first) / label, scope, pins=pins, code=digest(__file__), report=report
    )
