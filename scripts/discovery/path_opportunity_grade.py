"""Read the signed outcomes of the competing-break and activity models."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import path_opportunity_formula as formula
from scripts.discovery import products_opportunity_grade as k1
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "5f1286ec50dc4ca1901d4c05501af41fe4a2025b0ea0822027663ec86e065a90"
GRADES = {
    "history": "1fe7677796a80ddcfdc38e7b3941d234760a968383c79671f4066cccfb5cf671",
    "prospective": "28b4a1ca26be0b7b47a154397e570475d2bd5fa34ec798ef453874a8fb3be46e",
}
CASES = {"history": (580, 752, 578, 619), "prospective": (1394,)}


def attach(role):
    require(role in GRADES and data.digest(formula.OUTPUT) == PIN, "unsealed grouped inputs")
    proof, variants, orders, doc = formula.issue()
    require(proof == json.loads(formula.OUTPUT.read_bytes())["binding"], "different formula columns")
    source = formula.trial
    run = source.direct.event.trial(source.MODEL)
    receipt = run.root / f"{role}_grade.json"
    require(data.digest(receipt) == GRADES[role], "wrong signed comparator")
    anchor = json.loads(receipt.read_bytes())
    require(anchor["fit"] == source.FIT and anchor["pin"] == source.CONTROL, "changed reader")
    scores, adjusted, fields = variants[role]
    p = k1.inputs(role, doc["report"][role], orders[role], anchor)
    # All allocation and pressure checks refer to complete real positions.
    for column, key in (("share", "native"), ("pressure", "sensitivity"), ("area", "integral")):
        total = sum(fields[k + "_" + column] for k in source.CHANNELS)
        require(np.allclose(total, fields[key], atol=1e-4, rtol=1e-5), "invalid decomposition")
    fields.update(base=p.m.scores, score=scores["independent"], hazard=scores["hazard"] - p.m.scores)
    require(np.array_equal(fields["base"] + fields["native"], scores["independent"]), "control drift")
    return p, scores, fields, adjusted, anchor


def decomposition(p, prices, cells):
    live = p.m.sid >= 0
    at = np.arange(len(live)), np.minimum(p.target, live.shape[1] - 1)
    reached = p.target < live.shape[1]
    same = live & (p.m.groups == p.m.groups[at][:, None])
    report = {k: {} for k in cells}
    for name, z in prices.items():
        total = np.logaddexp.reduce(np.where(live[reached], z[reached], -np.inf), axis=1)
        actual = np.logaddexp.reduce(np.where(same[reached], z[reached], -np.inf), axis=1)
        truth = z[at][reached]
        lead = np.where(live, z, -np.inf).argmax(1)
        wrong = (~same[at[0], lead])[reached]
        for key, mask in cells.items():
            use = mask[reached]
            if use.any():
                report[key][name] = dict(
                    n=int(use.sum()),
                    formula=float((total - actual)[use].mean()),
                    structure=float((actual - truth)[use].mean()),
                    wrong_group=int(wrong[use].sum()),
                )
    return report


def alternatives(p, prices, cells):
    rows = k1.judge.common.outcomes(prices, p.m, p.target)
    primary = rows["independent"]
    rr = {k: v["rr"] for k, v in rows.items()}
    point, bands = k1.judge.common.intervals(
        p.role, p.family, p.cells, rr, [(k, "independent") for k in rows if k != "independent"]
    )
    details = {}
    for name, mask in cells.items():
        selected = mask & primary["match"]
        if not selected.any():
            continue
        details[name] = {
            k: dict(
                rr=float(v["rr"][mask].mean()),
                within=float(v["within"][mask].mean()),
                nll=float(v["nll"][selected].mean()),
                first=float(v["first"][mask].mean()),
            )
            for k, v in rows.items()
        }
    return dict(prices=point, comparisons=bands, slices=details)


def cases(p, scores, fields, adjusted):
    out = {}
    for i in CASES[p.role]:
        t = p.target[i]
        row = p.m.sid[i] >= 0
        if t >= len(row):
            continue
        top = np.argmax(np.where(row, scores["independent"][i], -np.inf))
        columns = [t, top]

        def observe(z):
            return dict(gap=float(z[i, t] - z[i, top]), rank=1 + int((row & (z[i] > z[i, t])).sum()))

        out[i] = dict(
            positions=[int(t), int(top)],
            same_formula=bool(p.m.groups[i, t] == p.m.groups[i, top]),
            channels={k: x[i, columns].tolist() for k, x in fields.items()},
            trials={k: observe(z) for k, z in scores.items()},
            changes={k: {name: observe(a) for name, a in group.items()} for k, group in adjusted.items()},
        )
    return out


def run(role, scope):
    p, scores, fields, adjusted, anchor = attach(role)
    result, cells = k1.compare(p, fields, scores, "independent", "hazard")
    for name, z in result["prices"].items():
        key = "products." + name
        if key in anchor["prices"]:
            require(abs(z - anchor["prices"][key]) < 1e-11, "different signed product baseline")
    selected = {
        k: cells[k]
        for k in cells
        if k
        in (
            "all",
            "np250",
            "v13_C2_np",
            "v13_C1",
            "heavy550_notwin",
            "enveda-np-examples",
            "many_cuts",
            "few_cuts",
        )
    }
    result.update(
        issue=formula.PIN,
        grader=data.digest(__file__),
        reference=GRADES[role],
        shared=data.digest(k1.__file__),
        formula=PIN,
        family=data.sha(p.family),
        owners=p.owners,
        truth=p.truth,
        partition=decomposition(p, scores, selected),
        grouped={k: alternatives(p, prices, selected) for k, prices in adjusted.items()},
        cases=cases(p, scores, fields, adjusted),
    )
    k1.publish(formula.trial.ROOT / "grade" / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=list(GRADES))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
