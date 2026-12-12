"""Evaluate each complete second-boundary path against the two signed raw controls."""

import argparse
import json

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PREVIOUS = {
    "history": "e8228676e9e6daec4c68417982820a5905de0d5920a0351463ea9481de0b83cf",
    "prospective": "1cd34f5e35157c805ea63ff242328509dfa2016d5b7a2d7c067582264927f737",
}


def verify(role, report):
    path = event.ROOT / "ion_hazard_issue" / f"{role}_grade.json"
    require(data.digest(path) == PREVIOUS[role], "changed first-boundary comparison")
    ref = json.loads(path.read_bytes())
    require(
        ref["pin"] == direct.HAZARD
        and ref["owners"] == report["owners"]
        and ref["truth"] == report["truth"]
        and ref["family"] == report["family"]
        and all(
            abs(report["prices"][k + ".hazard"] - ref["prices"][k + ".environment"]) < 1e-12
            for k in direct.POLICIES
        ),
        "different first-boundary credits",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("module")
    p.add_argument("fit")
    p.add_argument("pin")
    p.add_argument("role", choices=event.ROLES)
    args = p.parse_args()
    run = event.trial(args.module)
    role = args.role
    with usage.Scope() as scope:
        prices, menus, doc = direct.prices(run, args.fit, args.pin)
        result = grade.assess(role, prices[role], menus[role], doc["reports"][role]["owners"], run.PRIMARY[0])
        verify(role, result)
        result.update(matched=PREVIOUS[role], grader_direct=data.digest(__file__))
    grade.report(run, args.fit, args.pin, role, result, scope)
    for k in direct.POLICIES:
        print(k, "versus hazard", result["contrasts"][f"{k}.{run.PRIMARY[0]} - {k}.hazard"])


if __name__ == "__main__":
    main()
