"""Grade the optimizer contrast on two fixed development searches, including every raw miss."""

from __future__ import annotations

import argparse
import json

from casmi import usage
from scripts.discovery import cleavage_dynamics_issue as trial
from scripts.discovery import observed_conditional_cleavage_grade as baseline
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_withheld_grade as summary
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "cleavage_dynamics_issue"
REFERENCE = {
    "history": "f0b49c2b8a2cbd553d0e5e405b10b4f29f6133337f8dabb4ccbce733cd7604ba",
    "prospective": "a4799ab516533a3663a8754c9bde527036bb6897fe3caba2281df1b5976d1cb1",
}
PAIRS = tuple((a, b) for a, b in trial.COMPARISONS if not a.endswith("_joint"))


def replay(run, fit, pin):
    require(event.arms(run) == trial.MODELS and run.PRIMARY in PAIRS, "changed comparison")
    old_run = event.trial(baseline.TRIAL)
    old, previous = direct.load(old_run, baseline.FIT, baseline.PIN)
    effects, current = direct.load(run, fit, pin)
    prior.references(
        effects,
        event.arms(run).index("factor"),
        old,
        event.arms(old_run).index("factor"),
        previous["reports"],
        current["reports"],
    )
    del effects, old
    prices, menus, doc = direct.prices(run, fit, pin)
    require(doc == current, "changed raw effects")
    return prices, menus, doc


def assess(run, fit, pin, role):
    require(role in REFERENCE, "invalid development role")
    values, menus, doc = replay(run, fit, pin)
    path = event.ROOT / baseline.TRIAL / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "changed factor reference")
    previous = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    owner = data.sha(bank.ids)
    require(
        owner == previous["owners"] == doc["reports"][role]["owners"]
        and previous["fit"] == baseline.FIT
        and previous["pin"] == baseline.PIN,
        "different role",
    )
    labels = judge.labels(bank, layout, original)
    del bank, layout, z, original
    require(
        previous["family"] == data.sha(labels.family) and previous["truth"] == data.sha(labels.truth_key),
        "different graded roles",
    )
    rows, losses = {}, {}
    for policy in direct.POLICIES:
        menu, scores = menus[role][policy], values[role][policy]
        slot = ladder.target_slots(menu, labels)
        rows[policy] = common.outcomes(scores, menu, slot)
        losses[policy] = audit.costs(menu, scores, slot, rows[policy])
    rr = {f"{k}.{a}": row["rr"] for k, outcomes in rows.items() for a, row in outcomes.items()}
    pairs = tuple((f"{k}.{a}", f"{k}.{b}") for k in direct.POLICIES for a, b in PAIRS)
    prices, ci = common.intervals(role, labels.family, labels.cells, rr, pairs)
    grade.reference(role, labels, prices, owner)
    require(
        all(abs(prices[k + ".factor"] - previous["prices"][k + ".factor"]) < 1e-12 for k in direct.POLICIES),
        "different factor credits",
    )
    sources = (
        trial,
        baseline,
        event,
        direct,
        grade,
        anchored,
        judge,
        rank,
        common,
        ladder,
        audit,
        objective,
        prior,
    )
    result = dict(
        owners=owner,
        truth=previous["truth"],
        family=previous["family"],
        role=role,
        reference=REFERENCE[role],
        primary=list(run.PRIMARY),
        prices=prices,
        contrasts=ci,
        draws=8192,
        details={
            k: {p: summary.describe(m, rows[p], losses[p], "factor") for p in direct.POLICIES}
            for k, m in labels.cells.items()
            if m.any()
        },
        conditional_intervals={
            k: objective.intervals(labels.family, rows[k]["factor"]["match"], losses[k], PAIRS)
            for k in direct.POLICIES
        },
        sources={m.__name__: data.digest(m.__file__) for m in (*sources, summary)},
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=event.ROLES)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, result, scope)
    print("Products", result["contrasts"]["products.angular - products.factor"])
