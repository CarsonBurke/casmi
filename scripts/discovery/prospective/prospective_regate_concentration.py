"""Explain the presigned conditional odds by source and prior concentration."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_path_mass_grade as loss
from scripts.discovery import prospective_regate_grade as grade
from scripts.discovery import prospective_regate_issue as issue
from scripts.discovery.prospective_frame import require, sha

GRADES = {
    "history": "069c35102800a3dc763c7dea2b0d28c1b6ad6fb8cb0dc5533e9c7c1428610072",
    "prospective": "b4843614b785deb978b21f099c2bb7d87c4ce1b95da7a368a84c4e06f648ca09",
}


def describe(m, slot, labels, prices, raw):
    scores = dict(base=m.scores, native=m.native.astype(np.float64), **prices)
    rows = grade.common.outcomes(scores, m, slot)
    costs = loss.costs(m, scores, slot, rows)
    a, b = rows["unchanged"], rows["half"]
    require(np.allclose(costs["half"][1], costs["unchanged"][1], atol=1e-10, rtol=0), "moved formula mass")
    retained = a["match"]
    i = np.flatnonzero(retained)
    member = m.groups[i] == m.groups[i, slot[i], None]
    z = np.where(member, m.scores[i], -np.inf)
    p = np.zeros(len(slot))
    p[i] = np.exp(z.max(1) - np.logaddexp.reduce(z, axis=1))
    masks = dict(
        singleton=retained & ~a["competitors"],
        diffuse=a["competitors"] & (p <= 0.5),
        concentrated=a["competitors"] & (p > 0.5),
    )
    require(np.array_equal(sum(masks.values()), retained), "incomplete strata")
    result = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        anchor = raw[name]
        require(
            int(mask.sum()) == anchor["n"]
            and abs(p[mask].mean() - anchor["top"]) < 1e-12
            and abs(a["within"][mask].mean() - anchor["models"]["like"]["within"]) < 1e-10,
            "prior strata disagreement",
        )
        cells = {"other_instrument": ~labels.cells["tims"], **labels.cells}
        summary = {}
        for cell, keep in cells.items():
            select = keep & mask
            if not select.any():
                continue
            details = {
                k: dict(
                    first=float(r["first"][select].sum()),
                    rr=float(r["rr"][select].mean()),
                    within=float(r["within"][select].mean()),
                    nll=float(costs[k][0][select].mean()),
                    group_first=int(r["correct_group"][select].sum()),
                    own_first=int((r["within"][select] == 1).sum()),
                )
                for k, r in rows.items()
            }
            won = select & (a["rank"] != 1) & (b["rank"] == 1)
            lost = select & (b["rank"] != 1) & (a["rank"] == 1)
            summary[cell] = dict(
                n=int(select.sum()),
                p=float(p[select].mean()),
                measurements=details,
                won_same=int((won & a["correct_group"]).sum()),
                won_cross=int((won & ~a["correct_group"]).sum()),
                lost_same=int((lost & b["correct_group"]).sum()),
                lost_cross=int((lost & ~b["correct_group"]).sum()),
                unchanged_top=int((select & (a["top"] == b["top"])).sum()),
            )
        result[name] = summary
    return result


def run(role):
    anchor = grade.native.check(issue.ROOT / (role + "_grade.json"), GRADES[role])
    cfg = grade.native.check(issue.ROOT / "issue.json", grade.PIN)
    require(
        cfg["binding"] == issue.binding()
        and anchor["pin"] == grade.PIN
        and anchor["script"] == sha(grade.__file__),
        "changed conditional grade",
    )
    arrays = issue.inputs()
    prices = {}
    for arm in issue.reader.ARMS:
        m, base, delta = issue.components(arrays, role, arm, "like", "D")
        prices[arm] = {}
        for mode in ("unchanged", "half"):
            values = issue.portable.price(m.groups, m.native, base, delta, mode)
            key = f"{arm}.like.D.{mode}"
            require(
                cfg["reports"][role][key] == dict(prices=issue.reader.sha(values), slots=issue.support(m)),
                "changed signed response",
            )
            prices[arm][mode] = values
    labels, slots, old = grade.attach(role, arrays)
    summaries = {
        a: describe(
            arrays[0][role][a][0]["products"],
            slots[a],
            labels,
            prices[a],
            old["concentration"][a],
        )
        for a in issue.reader.ARMS
    }
    return dict(grade=GRADES[role], script=sha(__file__), role=role, results=summaries, **issue.BOUNDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=issue.ROLES)
    role = parser.parse_args().role
    path = issue.ROOT / (role + "_concentration.json")
    require(not path.exists(), "existing stratification")
    with usage.Scope() as scope:
        report = run(role)
    report.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(sha(path), report["process"])
