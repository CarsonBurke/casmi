"""Charge every raw query and separate formula and isomer gains on retained truths."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_withheld_grade as previous
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

COMPONENTS = (
    cross.PRIMARY,
    ("cross", "restricted"),
    ("cross", "blind"),
    ("outside", "cross"),
    ("hierarchy", "cross"),
    ("hierarchy", "separated"),
    ("hierarchy", "repeat"),
    ("integrated", "separated"),
)


def comparisons():
    pairs = grade.comparisons("cross", cross.ARMS, direct.POLICIES)
    pairs = tuple((b, a) if b.endswith(".hierarchy") and a.endswith(".cross") else (a, b) for a, b in pairs)
    contrasts = [(k, "repeat") for k in (*cross.MODELS, "hierarchy") if k not in cross.PRIMARY]
    contrasts.extend([("hierarchy", "separated"), ("hierarchy", "integrated"), ("integrated", "separated")])
    pairs += tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in contrasts)
    require(len(pairs) == len({frozenset(p) for p in pairs}) == 62, "changed simultaneous contrast family")
    return pairs


def replay(run, fit, pin):
    # Compare the complete repeated controls before using any answer. Retain
    # the original FP32 response channels for the hierarchical normalization.
    old = event.trial("yield_reader_issue")
    before, parent = direct.load(old, previous.PARENT_FIT, previous.PARENT)
    effects, issue = direct.load(run, fit, pin)
    prior.references(
        effects,
        event.arms(run).index("repeat"),
        before,
        event.arms(old).index("repeat"),
        parent["reports"],
        issue["reports"],
    )
    del before
    prices, menus, doc = direct.prices(run, fit, pin)
    require(doc == issue, "changed correction receipt")
    return cross.compose(run, prices, menus, effects), menus, doc


def outcomes(menu, labels, scores):
    slot = ladder.target_slots(menu, labels)
    rows = common.outcomes(scores, menu, slot)
    losses = audit.costs(menu, scores, slot, rows)
    require(
        np.allclose(losses["hierarchy"][0], losses["separated"][0], atol=1e-10, rtol=0)
        and np.allclose(losses["hierarchy"][1], losses["integrated"][1], atol=1e-10, rtol=0),
        "hierarchy NLL identity failed",
    )
    live = menu.sid >= 0
    # Includes every owner in a stratum, with misses at zero for RR.
    first = live.argmax(axis=1)
    competing = np.any(live & (menu.groups != menu.groups[np.arange(len(slot)), first, None]), axis=1)
    return rows, losses, competing


def decision(cell, rows, losses, a, b):
    new, old = rows[a], rows[b]
    delta = new["rr"] - old["rr"]
    improved = cell & (new["rank"] == 1) & (old["rank"] != 1)
    degraded = cell & (old["rank"] == 1) & (new["rank"] != 1)
    hit = cell & old["match"]
    conditional = losses[a][0] - losses[b][0]
    formula = losses[a][1] - losses[b][1]
    return dict(
        rr=float(delta[cell].mean()),
        vs_within=float((new["within"][cell] - old["within"][cell]).mean()),
        conditional_nll=float(conditional[hit].mean()) if hit.any() else None,
        formula_nll=float(formula[hit].mean()) if hit.any() else None,
        first_rescues=int(improved.sum()),
        first_losses=int(degraded.sum()),
        cross_rescues=int((improved & ~old["correct_group"]).sum()),
        cross_losses=int((degraded & ~new["correct_group"]).sum()),
        group_rescues=int((hit & new["correct_group"] & ~old["correct_group"]).sum()),
        group_losses=int((hit & ~new["correct_group"] & old["correct_group"]).sum()),
        group_nll_worse_5=int((hit & (formula > 5)).sum()),
        group_nll_better_5=int((hit & (formula < -5)).sum()),
    )


def describe(cell, rows, losses):
    result = previous.describe(cell, rows, losses, "repeat")
    result["decisions"] = {f"{a} - {b}": decision(cell, rows, losses, a, b) for a, b in COMPONENTS}
    return result


def conditional_intervals(family, rows, losses, *, draws=8192):
    """Unweighted retained acquisitions. Simultaneous across components and comparisons."""
    hit = rows["repeat"]["match"]
    columns = {}
    for a, b in COMPONENTS:
        structure = losses[a][0] - losses[b][0]
        formula = losses[a][1] - losses[b][1]
        pair = f"{a} - {b}"
        for name, value in (("structure", structure), ("formula", formula), ("total", structure + formula)):
            columns[(pair, name)] = value[hit]
    matrix = np.column_stack(list(columns.values()))
    ci, limits = round_grade.intervals(family[hit], matrix[..., None], draws=draws)
    result = {}
    for j, (pair, name) in enumerate(columns):
        result.setdefault(pair, {})[name] = dict(
            delta=float(matrix[:, j].mean()),
            ci95=ci[j, 0].tolist(),
            simultaneous95=limits[j, 0].tolist(),
        )
    return result


def assess(run, fit, pin, role):
    require(role in event.ROLES and run.PRIMARY == cross.PRIMARY, "wrong development role")
    prices, menus, doc = replay(run, fit, pin)
    path = event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(path) == previous.CONTROL[role], "changed repeated grade")
    old = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == old["owners"] == doc["reports"][role]["owners"], "different physical roster")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["pin"] == previous.PARENT
        and old["family"] == data.sha(labels.family)
        and old["truth"] == data.sha(labels.truth_key),
        "different grading authority",
    )
    rows, losses, competing = {}, {}, {}
    for p in direct.POLICIES:
        rows[p], losses[p], competing[p] = outcomes(menus[role][p], labels, prices[role][p])
    rr = {f"{p}.{a}": v["rr"] for p, base in rows.items() for a, v in base.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, comparisons())
    grade.reference(role, labels, points, owner)
    require(
        all(abs(points[k + ".repeat"] - old["prices"][k + ".repeat"]) < 1e-12 for k in direct.POLICIES),
        "repeat measurement changed",
    )
    a, b = (rows[p]["repeat"]["match"] for p in ("products", "full"))
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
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
        support={
            p: {
                k: describe(mask, rows[p], losses[p])
                for k, mask in (("multiple", competing[p]), ("at_most_one", ~competing[p]))
                if mask.any()
            }
            for p in direct.POLICIES
        },
        conditional_intervals={
            p: conditional_intervals(labels.family, rows[p], losses[p]) for p in direct.POLICIES
        },
        hierarchical={p: data.sha(prices[role][p]["hierarchy"]) for p in direct.POLICIES},
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                cross,
                cross.path_marginal,
                previous,
                prior,
                audit,
                common,
                grade,
                anchored,
                direct,
                ladder,
                round_grade,
            )
        },
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit")
    cli.add_argument("pin")
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    trial = event.trial(cross.TRIAL)
    with usage.Scope() as scope:
        result = assess(trial, args.fit, args.pin, args.role)
    grade.report(trial, args.fit, args.pin, args.role, result, scope)
    for policy in direct.POLICIES:
        for left, right in (
            cross.PRIMARY,
            ("cross", "restricted"),
            ("hierarchy", "cross"),
            ("hierarchy", "separated"),
        ):
            key = f"{policy}.{left} - {policy}.{right}"
            print(key, result["contrasts"][key], flush=True)
