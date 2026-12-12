"""Grade signed production rival estimates in fixed v13 slots."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import retrieval_free_grade as control
from scripts.discovery import retrieval_race_v13 as issue
from scripts.discovery import round_grade, system_grade
from scripts.discovery.refit_model_data import digest, require


def run(name, generation, pin):
    prices = issue.read(name, generation, pin)
    slots, z, outcome, family, masks, member = control.panel(name, prices)
    source = control.source_positions(slots, z, member)
    formula = control.old.Positions(slots, z)
    baseline = outcome(z)
    require(np.array_equal(outcome(source.adjust(prices["free"], 0)), baseline), "incorrect source control")
    values = {"v13": baseline, "listed_v13": outcome(z, True)}
    for tag in ("duplex", "free", "rank", "adaptive", "three", "four"):
        raw = prices[tag].astype(float)
        values[tag] = outcome(raw)
        values["listed_" + tag] = outcome(raw, True)
        for slope in (0.25,):
            values[f"formula_{tag}_{slope}"] = outcome(formula.adjust(raw, slope))
            values[f"{tag}_{slope}"] = outcome(source.adjust(raw, slope))
    pairs = [(k, "v13") for k in values if not k.startswith("listed_") and k != "v13"]
    for other in ("duplex", "rank", "adaptive", "three", "four"):
        pairs.extend([(x.replace("free", other), x) for x in values if "free" in x])
    pairs.append(("listed_free", "listed_v13"))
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
    report.update(source=pin, code=digest(__file__), allow_promotion=False, listed_slots=int(member.sum()))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("generation", "issue", "name"):
        p.add_argument("--" + key, required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = run(args.name, args.generation, args.issue)
    result.update(scope=scope.report(), process=usage.process())
    path = issue.fit.ROOT / f"v13_{args.name}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
    for k in ("all", "exact", "sparse"):
        if k in result["scores"]:
            print(k, result["scores"][k])
