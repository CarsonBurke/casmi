"""Compare scan-specific and bundle-level formation rates on sealed raw menus."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_withheld_grade as previous
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "d340ca8593ba7db759a5245f8ed93b430b1427df42e3a02ec4e3751ef6970bfd"
PIN = "d2ff498b2a752f447edc2a9c761c5292dcad7a3b1a045222661be4137a9113e0"
TRIAL = "acquisition_hazard_issue"
ARMS = ("paired", "hazard", "metadata", "bundle", "scan", "public", "repeat", "erased")


def comparisons(keys):
    require(tuple(keys) == ARMS, "wrong acquisition response order")
    pairs = grade.comparisons("scan", keys, direct.POLICIES)
    pairs += tuple(
        (f"{k}.{arm}", f"{k}.repeat") for k in direct.POLICIES for arm in ("metadata", "bundle", "public")
    )
    require(len(pairs) == len(set(pairs)) == 40, "wrong comparison family")
    return pairs


def describe(mask, rows, losses):
    """Keep repeat as the common control, separately count scan vs bundle decisions."""
    result = previous.describe(mask, rows, losses, "repeat")
    scan = rows["scan"]
    bundle = rows["bundle"]
    require(np.array_equal(scan["match"], bundle["match"]), "unmatched acquisition competitors")
    hit = mask & scan["match"]
    gain = hit & (scan["rank"] == 1) & (bundle["rank"] != 1)
    drop = hit & (scan["rank"] != 1) & (bundle["rank"] == 1)
    result["scores"]["scan"]["vs_bundle"] = dict(
        changed=int((mask & (scan["top"] != bundle["top"])).sum()),
        first_rescues=int(gain.sum()),
        first_losses=int(drop.sum()),
        cross_rescues=int((gain & ~bundle["correct_group"]).sum()),
        cross_losses=int((drop & ~scan["correct_group"]).sum()),
    )
    return result


def assess(run, fit, pin, role):
    require(
        role in previous.CONTROL
        and role in event.ROLES
        and run.name == TRIAL
        and run.PRIMARY == ("scan", "repeat")
        and (fit, pin) == (FIT, PIN),
        "wrong development grade",
    )
    # Verify the exact repeat tensor on *every* policy and role before any labels.
    values, menus, doc = previous.replay(run, fit, pin)
    keys = tuple(values[role]["products"])
    pairs = comparisons(keys)
    require(
        all(tuple(values[k][p]) == keys for k in event.ROLES for p in direct.POLICIES),
        "inconsistent alternatives",
    )
    path = event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(path) == previous.CONTROL[role], "invalid repeat control")
    old = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == old["owners"] == doc["reports"][role]["owners"], "different raw population")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["pin"] == previous.PARENT
        and old["family"] == data.sha(labels.family)
        and old["truth"] == data.sha(labels.truth_key),
        "changed answers or families",
    )
    rows, losses = {}, {}
    for policy in direct.POLICIES:
        menu = menus[role][policy]
        slot = ladder.target_slots(menu, labels)
        prices = values[role][policy]
        rows[policy] = common.outcomes(prices, menu, slot)
        losses[policy] = audit.costs(menu, prices, slot, rows[policy])
    rr = {f"{p}.{a}": r["rr"] for p, d in rows.items() for a, r in d.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, pairs)
    grade.reference(role, labels, points, owner)
    require(
        all(abs(points[k + ".repeat"] - old["prices"][k + ".repeat"]) < 1e-12 for k in direct.POLICIES),
        "repeat credit changed",
    )
    a, b = (rows[p]["repeat"]["match"] for p in ("products", "full"))
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
    require(
        np.array_equal(cells["single"], ~cells["multi"])
        and (role != "history" or cells["heavy550_notwin"].any()),
        "missing acquisition or heavy strata",
    )
    report = dict(
        owners=owner,
        truth=old["truth"],
        family=old["family"],
        role=role,
        prices=points,
        contrasts=ci,
        reference=previous.CONTROL[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: describe(mask, rows[p], losses[p]) for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (audit, common, grade, anchored, previous, ladder, previous.prior)
        },
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(previous.CONTROL))
    args = parser.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, result, scope)
    for policy in direct.POLICIES:
        for reference in ("repeat", "bundle"):
            key = f"{policy}.scan - {policy}.{reference}"
            print(key, result["contrasts"][key])
