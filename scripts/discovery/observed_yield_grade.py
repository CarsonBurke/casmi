"""Compare measured yield against the signed independent path reader on raw menus."""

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
from scripts.discovery import observed_path_mass as mass
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def references(effects, reference_index, old, index, parent, current):
    """Fail before reading any labels on even one changed reference value."""
    require(tuple(effects) == tuple(old) == event.ROLES, "missing raw role")
    for role in event.ROLES:
        require(
            current[role]["owners"] == parent[role]["owners"]
            and current[role]["rows"] == parent[role]["rows"]
            and tuple(effects[role]) == tuple(old[role]) == direct.POLICIES,
            "different populations",
        )
        for policy in direct.POLICIES:
            new = effects[role][policy][reference_index]
            before = old[role][policy][index]
            require(
                new.dtype == before.dtype == np.float32
                and np.array_equal(new.view(np.uint32), before.view(np.uint32))
                and np.isfinite(before).all()
                and new.shape == before.shape,
                "misaligned path effects",
            )


def replay(run, fit, pin):
    old_run = event.trial("path_reader_issue")
    index = event.arms(old_run).index("independent")
    before, parent = direct.load(old_run, mass.FIT, mass.PATHS)
    effects, current = direct.load(run, fit, pin)
    references(
        effects, event.arms(run).index("independent"), before, index, parent["reports"], current["reports"]
    )
    del before, effects
    prices, menus, doc = direct.prices(run, fit, pin)
    require(doc == current, "different direct release")
    return prices, menus, doc


def describe(mask, rows, losses):
    ref = rows["independent"]
    hit = mask & ref["match"]
    summary = common.summarize(rows, mask)
    for k, row in rows.items():
        s, f = losses[k]
        add = hit & (row["rank"] == 1) & (ref["rank"] != 1)
        drop = hit & (row["rank"] != 1) & (ref["rank"] == 1)
        summary["scores"][k].update(
            formula_nll=float(f[hit].mean()) if hit.any() else None,
            structure_nll=float(s[hit].mean()) if hit.any() else None,
            vs_independent=dict(
                first_rescues=int(add.sum()),
                first_losses=int(drop.sum()),
                cross_rescues=int((add & ~ref["correct_group"]).sum()),
                cross_losses=int((drop & ~row["correct_group"]).sum()),
                formula_worse_5=int((hit & (f - losses["independent"][1] > 5)).sum()),
                formula_better_5=int((hit & (losses["independent"][1] - f > 5)).sum()),
            ),
            group_over_5=int((hit & (f > 5)).sum()),
            within_over_5=int((hit & (s > 5)).sum()),
        )
    return summary


def assess(run, fit, pin, role):
    require(role in event.ROLES, "development only")
    values, menus, doc = replay(run, fit, pin)
    p = event.ROOT / "path_reader_issue" / f"{role}_grade.json"
    require(data.digest(p) == audit.CONTROL[role], "invalid independent path grades")
    old = json.loads(p.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == old["owners"] == doc["reports"][role]["owners"], "different physical roster")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["pin"] == mass.PATHS
        and old["family"] == data.sha(labels.family)
        and old["truth"] == data.sha(labels.truth_key),
        "different truth or uncertainty cells",
    )
    rows, losses = {}, {}
    for policy in direct.POLICIES:
        menu = menus[role][policy]
        slot = ladder.target_slots(menu, labels)
        scores = values[role][policy]
        rows[policy] = common.outcomes(scores, menu, slot)
        losses[policy] = audit.costs(menu, scores, slot, rows[policy])
    rr = {f"{k}.{a}": v["rr"] for k, base in rows.items() for a, v in base.items()}
    keys = tuple(rows["products"])
    require(all(tuple(x) == keys for x in rows.values()), "different alternatives")
    pairs = grade.comparisons(run.PRIMARY[0], keys, direct.POLICIES)
    prices, ci = common.intervals(role, labels.family, labels.cells, rr, pairs)
    grade.reference(role, labels, prices, owner)
    require(
        all(
            abs(prices[k + ".independent"] - old["prices"][k + ".independent"]) < 1e-12
            for k in direct.POLICIES
        ),
        "independent path grade changed",
    )
    a = rows["products"]["independent"]["match"]
    b = rows["full"]["independent"]["match"]
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
    result = dict(
        owners=owner,
        truth=old["truth"],
        family=old["family"],
        role=role,
        prices=prices,
        contrasts=ci,
        reference=audit.CONTROL[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: describe(m, rows[p], losses[p]) for p in direct.POLICIES}
            for k, m in cells.items()
            if m.any()
        },
        sources={m.__name__: data.digest(m.__file__) for m in (audit, common, grade, anchored)},
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=event.ROLES)
    args = parser.parse_args()
    run = event.trial("yield_reader_issue")
    with usage.Scope() as scope:
        result = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, result, scope)
    for k in direct.POLICIES:
        print(k, result["contrasts"][f"{k}.combined - {k}.independent"])
