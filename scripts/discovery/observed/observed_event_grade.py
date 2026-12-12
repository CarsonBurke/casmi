"""Identical raw decisions and prior anchors for candidate-local physical interventions."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer_grade as grade
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

REFERENCE = {
    "history": "a128b3e39e4dcc54e88e700830df707fb40d2d5983d7c20f9ad0b00cffecc91e",
    "prospective": "4e5cdc383f1ab6628799b02316409779448ceabef560503937fe6682b547bf5f",
}


def comparisons(primary, arms, bases):
    require(
        primary in arms and "paired" in arms and set(bases) <= set(event.BASES), "unknown physical comparison"
    )
    pairs = []
    for k in bases:
        for a in arms:
            if a != "paired":
                pairs.append((f"{k}.{a}", f"{k}.paired"))
            if a not in ("paired", primary):
                pairs.append((f"{k}.{primary}", f"{k}.{a}"))
    for a, b in (("full", "joint"), ("products", "full")):
        if a in bases and b in bases:
            pairs.extend((f"{a}.{arm}", f"{b}.{arm}") for arm in arms)
    return tuple(pairs)


def reference(role, labels, points, owner):
    if "transfer.paired" in points:
        common.reference(role, labels, owner, points)
    path = event.products.ROOT / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "different product grade")
    anchor = json.loads(path.read_bytes())
    require(
        anchor["pin"] == event.PAIRED
        and anchor["family"] == data.sha(labels.family)
        and anchor["truth"] == data.sha(labels.truth_key)
        and anchor["owners"] == owner
        and abs(anchor["prices"]["paired"] - points["products.paired"]) < 1e-12
        and abs(anchor["prices"]["old"] - points["full.paired"]) < 1e-12,
        "changed early controls",
    )


def assess(role, prices, menus, owner, primary):
    """Supports either the three sparse increments or complete two-path menus."""
    require(
        role in REFERENCE and ("products" in prices and "full" in prices),
        "no answer access for incomplete trials or visible test",
    )
    arms = tuple(prices["products"])
    require(all(tuple(m) == arms for m in prices.values()), "inconsistent arms")
    pairs = comparisons(primary, arms, tuple(prices))
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    require(data.sha(bank.ids) == owner, "different physical roster")
    del z
    if "joint" in prices:
        require(
            all(
                np.array_equal(getattr(original["evidence"], k), getattr(menus["late"], k))
                for k in ("sid", "positions", "groups", "native")
            ),
            "wrong evidence anchors",
        )
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    rows = {}
    slots = {}
    for base, values in prices.items():
        policy = base if base in event.POLICIES else "late"
        m = menus[policy]
        if policy not in slots:
            slots[policy] = grade.target_slots(m, labels)
        rows[base] = common.outcomes(values, m, slots[policy])
    rr = {f"{b}.{a}": v["rr"] for b, group in rows.items() for a, v in group.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, pairs)
    reference(role, labels, points, owner)
    cells = dict(labels.cells)
    full = rows["full"]["paired"]["match"]
    product = rows["products"]["paired"]["match"]
    cells.update(product_only=product & ~full, early_only=full & ~product, both=full & product)
    if "joint" in rows:
        late = rows["joint"]["paired"]["match"]
        cells.update(new_product=product & ~late, new_full=full & ~late, common=product & full & late)
    return dict(
        role=role,
        owners=owner,
        truth=data.sha(labels.truth_key),
        family=data.sha(labels.family),
        references=[REFERENCE[role], *common.REFERENCE[role]],
        draws=8192,
        prices=points,
        contrasts=ci,
        details={
            k: {base: common.summarize(row, mask) for base, row in rows.items()}
            for k, mask in cells.items()
            if mask.any()
        },
        grader=data.digest(__file__),
        common=data.digest(common.__file__),
        allow_promotion=False,
    )


def report(run, fit, pin, role, result, scope):
    result.update(fit=fit, pin=pin, trial=run.name, usage=usage.process(), scope=scope.report())
    path = run.root / f"{role}_grade.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(role, data.digest(path), result["usage"], result["scope"])
    print(result["prices"])
    for base in event.BASES:
        k = f"{base}.{run.PRIMARY[0]} - {base}.paired"
        if k in result["contrasts"]:
            print(k, result["contrasts"][k])


def main(driver):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=event.ROLES)
    args = parser.parse_args()
    run, role = event.trial(args.module), args.role
    with usage.Scope() as scope:
        prices, menus, doc = driver.prices(run, args.fit, args.pin)
        result = assess(role, prices[role], menus[role], doc["reports"][role]["owners"], run.PRIMARY[0])
    report(run, args.fit, args.pin, role, result, scope)


if __name__ == "__main__":
    main(event)
