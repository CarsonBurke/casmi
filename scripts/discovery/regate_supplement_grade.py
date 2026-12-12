"""Read the locked supplemental responses on the two exposed competitions only."""

from __future__ import annotations

import argparse
import json

from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import regate_innovation_grade as control
from scripts.discovery import regate_supplement_prices as trial
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "7d42764e94bfd4c03f647c6f20df32f1ac8efdd438c5edff1712bdb091de9fab"
PREVIOUS = {
    "history": "4aa81ec8f1b7548a85b3e9386474ce832c04a271a436c545d0b73030b84f1876",
    "prospective": "57cdf9aac0b535fb7f45335d35797ca870535a026c086848c7143892b3222d19",
}
ROOT = trial.source.ROOT


def attach(role, owner):
    require(role in trial.source.ROLES, "unsupported roster")
    last = json.loads(rel_issue._read(control.ROOT / role / "report.json", PREVIOUS[role], 2 << 20))
    require(
        last["scope_owners"] == owner
        and last["issue"] == trial.PREVIOUS == control.PIN
        and last["grader"] == digest(control.__file__)
        and all(last[k] is val for k, val in trial.prior.reference.BOUNDS.items()),
        "wrong comparison",
    )
    labels, _, _ = control.attach(role, owner)
    require(
        sha(labels.family) == last["family"] and sha(labels.truth_key) == last["truth"],
        "changed reference answers",
    )
    return labels, last


def run(role, scope):
    views, proof = trial.load(PIN)
    owner = proof["owners"][role]
    labels, previous = attach(role, owner)
    rr, strata, concentration = {}, {}, {}
    for arm in trial.ARMS:
        points, details, groups, selected, loss = control.evidence(labels, views[role][arm], True)
        rr.update({arm + "." + k: z for k, z in points.items()})
        strata[arm], concentration[arm] = details, groups
        if arm == "balanced":
            pairs = [(f"{d}.{a}", f"{d}.{b}") for d in trial.OFFSETS for a, b in trial.PAIRS]
            conditional = control.conditional.intervals(labels.family, selected["D.scalar"], loss, pairs)
    prices, intervals = control.judge.common.intervals(
        role, labels.family, labels.cells, rr, trial.families()
    )
    for arm in trial.ARMS:
        for offset in trial.OFFSETS:
            for key in trial.CONTROLS:
                name = f"{arm}.{offset}.{key}"
                view = f"{offset}.{key}"
                require(
                    abs(prices[name] - previous["prices"][name]) < 1e-12
                    and strata[arm][view] == previous["strata"][arm][view],
                    "different original controls",
                )
    result = dict(
        prices=prices,
        contrasts=intervals,
        primary=intervals[trial.PRIMARY],
        conditional=conditional,
        strata=strata,
        concentration=concentration,
        grader=digest(__file__),
        issue=PIN,
        projection=proof["binding"]["projection"],
        previous=PREVIOUS[role],
        scope_owners=owner,
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        draws=8192,
        coefficients=proof["coefficients"],
        previous_coefficients=proof["previous"],
        caution="Exposed production diagnostics only. Additional contact may affect both training arms and both populations.",
        **trial.prior.reference.BOUNDS,
    )
    print("primary", result["primary"], flush=True)
    control.report.publication.publish(ROOT / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=trial.source.ROLES)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
