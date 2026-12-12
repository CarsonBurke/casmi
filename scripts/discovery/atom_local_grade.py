"""Historical H1 and NP500 diagnostics for a frozen six-way endpoint intervention."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import atom_literal_grade as grade
from scripts.discovery import atom_local_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

MODELS = ("endpoint", "grounded")
PRIMARY = ("local", "intact", "global")
CONTROLS = ("count", "erased", "swapped")


def extract(scores, name, fit):
    raw = {arm: scores[f"{name}_{fit}_{arm}"].astype(np.float64) for arm in issue.ARMS}
    require(
        all(z.shape == raw["intact"].shape and z.ndim == 1 and np.isfinite(z).all() for z in raw.values()),
        "invalid scores",
    )
    raw["local"] = raw["intact"] - raw["count"]
    return raw


def compare(source, outcome, scores):
    z = source.z
    values = dict(v13=outcome(z), listed_v13=outcome(z, True))
    require(np.array_equal(values["v13"], outcome(source.adjust(z, 0))), "wrong control")
    primary = []
    diagnostics = []
    for fit, results in scores.items():
        for arm, raw in results.items():
            require(raw.shape == z.shape, "wrong axis")
            tag = fit + "_" + arm
            values[tag] = outcome(raw)
            values["listed_" + tag] = outcome(raw, True)
            values["mass_" + tag] = outcome(grade.mass(source, raw))
            if arm in PRIMARY:
                primary.append(("mass_" + tag, "v13"))
                values["fixed_" + tag] = outcome(source.adjust(raw, 0.25))
                diagnostics.append(("fixed_" + tag, "v13"))
        for control in CONTROLS:
            for prefix in ("", "mass_", "listed_"):
                label = prefix + fit + "_"
                diagnostics.append((label + "intact", label + control))
    for arm in issue.ARMS:
        for prefix in ("", "listed_"):
            diagnostics.append((prefix + "grounded_" + arm, prefix + "endpoint_" + arm))
    require(len(primary) == 6, "missing primary")
    return values, primary, diagnostics


def run(name, pin, grounded):
    proof = read_receipt(issue.ROOT / "issue.json", pin)
    require(
        not proof["allow_evaluation"]
        and not proof["allow_promotion"]
        and proof["binding"] == issue.binding(grounded),
        "unsealed outputs",
    )
    outputs = vars(issue.data.archive.load(issue.ROOT / "scores.npz", proof["sha256"]))
    all_scores = {p: {fit: extract(outputs, p, fit) for fit in MODELS} for p in issue.data.PANELS}
    scores = all_scores[name]
    slots, z, outcome, family, masks, member = grade.ref.panel(
        name, dict(free=scores["endpoint"]["intact"], depth=outputs[name + "_depth"])
    )
    source = grade.ref.source_positions(slots, z, member)
    values, primary, controls = compare(source, outcome, scores)
    report = grade.summarize(family, masks, values, primary)
    diagnostic = grade.summarize(family, masks, values, controls)
    for key in masks:
        report[key]["diagnostics"] = diagnostic[key]["contrasts"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=issue.data.PANELS)
    parser.add_argument("pin")
    parser.add_argument("grounded")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = run(args.name, args.pin, args.grounded)
        issue.data.archive.publish(
            issue.ROOT / f"{args.name}.json",
            scope,
            source=vars(args),
            code=digest(__file__),
            adapter=digest(grade.__file__),
            allow_evaluation=False,
            allow_promotion=False,
            report=report,
        )
