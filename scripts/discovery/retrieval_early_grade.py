"""Family-held score dynamics on the original v13 nominations."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import retrieval_early as issue
from scripts.discovery import retrieval_free_grade as old
from scripts.discovery import retrieval_null_grade as prior
from scripts.discovery import round_grade, system_grade, v13_scalar_audit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "cc58dce45a7e63a23f4b4c306f4d206a4f6eed1f65d8a09af6e17be0d693222b"


def calibration(name, window, slots, transfer):
    if name == "w1":
        ids = issue.null.previous.previous.drawings.axes()[0]
        panel = v13_scalar_audit.align(ids)
        labels = (
            slots[window.rows]
            .select("qid", "mk")
            .join(
                panel.select("qid", "truth_key", "merged_family"),
                on="qid",
                how="left",
                validate="m:1",
                maintain_order="left",
            )
        )
        require(not any(labels.null_count().row(0)), "missing calibration owner")
        hit = (labels["mk"] == labels["truth_key"]).to_numpy()
        family = labels["merged_family"].to_numpy()
    else:
        saved = read_receipt(issue.ROOT / "w1.json", transfer)
        require(
            saved["source"] == PIN and saved["code"] == digest(__file__), "wrong transferred coefficients"
        )
    result = {}
    params = {}
    for key, n in (("rank", 2), ("trajectory", 7)):
        x = window.x[:, :n]
        if name == "w1":
            price, params[key] = prior.crossfit(x, window.groups, hit, family)
        else:
            price = x @ np.asarray(saved["params"][key]["full"])
        result[key] = window.swap(price)
    return result, params


def run(name, transfer):
    prices = issue.read(name, PIN)
    common = issue.null.read(name, prior.PIN)
    require(np.array_equal(prices["duplex"], common["duplex"]), "control changed")
    slots, z, outcome, family, masks, member = old.panel(name, dict(prices, free=prices["e6"]))
    source = old.source_positions(slots, z, member)
    baseline = outcome(z)
    window = prior.Window(source, prior.signals(common))
    terms = {f"e{i}": prices[f"e{i}"].astype(float) for i in issue.STEPS}
    terms["e24"] = prices["duplex"].astype(float)
    window.x[:, 2:] = np.column_stack([v[window.rows] for v in terms.values()])
    require(np.array_equal(baseline, outcome(window.swap(window.x[:, 0]))), "nomination control")
    calibrated, params = calibration(name, window, slots, transfer)
    values = {"v13": baseline, "listed_v13": outcome(z, True)}
    for k, v in calibrated.items():
        values[k] = outcome(v)
    terms["late"] = terms["e24"] - terms["e6"]
    for tag, raw in terms.items():
        values[tag] = outcome(raw)
        values["listed_" + tag] = outcome(raw, True)
        values["pos_" + tag] = outcome(source.adjust(raw, 0.25))
        values["neg_" + tag] = outcome(source.adjust(raw, -0.25))
    pairs = [(k, "v13") for k in values if k.startswith(("pos_", "neg_"))]
    pairs.extend((prefix + k, prefix + "e24") for k in terms if k != "e24" for prefix in ("", "listed_"))
    pairs.extend([("rank", "v13"), ("trajectory", "v13"), ("trajectory", "rank")])
    if name == "w1":
        report = system_grade.intervals(family, masks, values, pairs)
    else:
        report = dict(scores={}, counts={}, contrasts={f"{a} - {b}": {} for a, b in pairs})
        for key, mask in masks.items():
            changes = np.stack([(values[a] - values[b])[mask] for a, b in pairs], axis=1)
            point, band = round_grade.intervals(family[mask], changes[:, :, None])
            report["scores"][key] = {k: float(v[mask].mean()) for k, v in values.items()}
            report["counts"][key] = dict(n=int(mask.sum()), families=len(np.unique(family[mask])))
            for i, (a, b) in enumerate(pairs):
                report["contrasts"][f"{a} - {b}"][key] = dict(
                    delta=float(changes[:, i].mean()),
                    ci95=point[i, 0].tolist(),
                    simultaneous95=band[i, 0].tolist(),
                )
    report.update(source=PIN, code=digest(__file__), transfer=transfer, params=params, allow_promotion=False)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", choices=issue.null.previous.PANELS, required=True)
    p.add_argument("--transfer")
    args = p.parse_args()
    require((args.name == "w1") == (args.transfer is None), "wrong transfer")
    with usage.Scope() as scope:
        result = run(args.name, args.transfer)
    result.update(scope=scope.report(), process=usage.process())
    path = issue.ROOT / f"{args.name}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
