"""Explain archived 48-to-eligible changes. No new predictions, fitting or selections."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as fit
from scripts.v33 import response_coverage_fit as cf
from scripts.v33 import response_coverage_judge as grade

REPORT_SHA = "13ba5292f647aa74fe8d0214f25c32e5bc7fbedd3143038373ebfe3b773ca9b7"
OUTPUT = cf.coverage.ROOT / "attribution.json"


def category(name):
    if name in ("raw", "obs", "unmatched", "smooth"):
        return "global"
    if ".cos" in name:
        return "affinity"
    family, role, feature = name.split(".")
    require(family in ("conditional", "evidence") and role in ("shared", "unique"), "unknown coordinate")
    return ".".join((role, "weighted" if feature.endswith("_w") else "uniform", family))


def terms(model, names, x):
    require(list(names) == model["columns"], "column drift")
    keep = pc.arm_indices(names, "conditional")
    coeff = np.asarray(model["arms"]["conditional"]["beta"])
    z = (x / np.asarray(model["scale"])).clip(-8, 8)[:, keep]
    return z * coeff


def decomposition(names, old, expanded, base_model, refit, margins):
    """The order is input change at fixed coefficients, then refit at fixed inputs."""
    a = terms(base_model, names, old)
    b = terms(base_model, names, expanded)
    c = terms(refit, names, expanded)
    groups = np.array([category(k) for k in np.asarray(names)[pc.arm_indices(names, "conditional")]])
    sign = np.tile([1.0, -1.0], len(old) // 2)
    z = {k: v.reshape(-1) * sign for k, v in margins.items()}
    shifts = {}
    for key, values, ref in (
        ("uncap", b - a, z["uncapped"] - z["base"]),
        ("refit", c - b, z["eligible"] - z["uncapped"]),
    ):
        grouped = {k: (values[:, groups == k].sum(1) * sign) for k in np.unique(groups)}
        require(
            np.allclose(sum(grouped.values()), ref, atol=1e-12, rtol=1e-12), "failed to reconstruct margin"
        )
        shifts[key] = dict(grouped, total=ref)
    require(not shifts["uncap"]["global"].any(), "changed global likelihood inputs")
    responses = {}
    for name in ("uncapped", "eligible", "nested"):
        before, after = z["base"], z[name]
        nll = np.logaddexp(0, -after) - np.logaddexp(0, -before)
        m = np.sign(after) - np.sign(before)
        changes = {}
        for label, mask in (("damage", m < 0), ("rescue", m > 0), ("stable", m == 0)):
            row = dict(n=int(mask.sum()), delta_nll=float(nll[mask].sum() / len(m)))
            if mask.any():
                row.update(before=float(before[mask].mean()), after=float(after[mask].mean()))
                if name != "nested":
                    row["shift"] = {
                        key: {k: float(v[mask].mean()) for k, v in values.items()}
                        for key, values in shifts.items()
                        if key == "uncap" or name == "eligible"
                    }
            changes[label] = row
        responses[name] = changes
    return responses


def explain():
    require(not OUTPUT.exists(), "attribution issued")
    report = json.loads(checked(grade.REPORT, REPORT_SHA).read_bytes())
    artifact = json.loads(checked(cf.MODEL, report["model"]).read_bytes())
    ext = artifact["bindings"]["extension"]
    require(artifact["bindings"] == cf.bindings(ext), "fit drift")
    pairs, data = cf.read(ext)
    p, ids = fit.split(pairs, True)
    near = p["similarity"].to_numpy() >= 0.5
    require(near.sum() == 261, "wrong diagnostic split")
    obs, g, bounds, code = data.take(ids[np.repeat(near, 2)])
    it = cf.subsets(obs, g, bounds, code)
    names, old, _ = pc.features(*next(it)[1])
    other, expanded, _ = pc.features(*next(it)[1])
    require(other == names and np.array_equal(old[:, :4], expanded[:, :4]), "changed coordinate order")
    with np.load(checked(grade.MARGINS, report["tape"]), allow_pickle=False) as tape:
        margins = {k: tape[k][near] for k in ("base", "uncapped", "eligible", "nested")}
    cells = decomposition(names, old, expanded, cf.baseline_model(), artifact["models"]["eligible"], margins)
    return dict(report=REPORT_SHA, script=fit.digest(Path(__file__)), close=cells)


if __name__ == "__main__":
    with Scope() as scope:
        report = explain()
    run = dict(usage=process(), scope=scope.report())
    with OUTPUT.open("x") as out:
        json.dump(dict(report, **run), out, allow_nan=False, indent=2)
        out.write("\n")
    print(json.dumps(dict(attribution=fit.digest(OUTPUT), **run), allow_nan=False))
