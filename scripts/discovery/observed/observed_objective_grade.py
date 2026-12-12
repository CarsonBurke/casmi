"""Matched raw decisions for physical trials that repeat the cross-formula checkpoint."""

from __future__ import annotations

import json

import numpy as np

from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_cross_grade as baseline
from scripts.discovery import observed_cross_scale as controls
from scripts.discovery import observed_cross_scale_grade as references
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_withheld_grade as earlier
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require


def comparisons(run, pairs):
    labels = set(event.arms(run))
    require(
        {"cross", "repeat"} <= labels
        and run.PRIMARY in pairs
        and run.PRIMARY[0] != "cross"
        and all(a != b and {a, b} <= labels for a, b in pairs)
        and len({frozenset(p) for p in pairs}) == len(pairs),
        "invalid control family",
    )
    result = [(f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in pairs]
    result.extend((f"products.{a}", f"full.{a}") for a in (run.PRIMARY[0], "cross"))
    return tuple(result)


def check(run, effects, doc):
    """The two reader controls must agree on every physical score, including padding."""
    reference = event.trial(cross.TRIAL)
    old, parent = direct.load(reference, controls.FIT, controls.PIN)
    for arm in ("cross", "repeat"):
        prior.references(
            effects,
            event.arms(run).index(arm),
            old,
            event.arms(reference).index(arm),
            parent["reports"],
            doc["reports"],
        )
    del old
    reference = event.trial("yield_reader_issue")
    old, parent = direct.load(reference, earlier.PARENT_FIT, earlier.PARENT)
    prior.references(
        effects,
        event.arms(run).index("repeat"),
        old,
        event.arms(reference).index("repeat"),
        parent["reports"],
        doc["reports"],
    )


def replay(run, fit, pin):
    effects, locked = direct.load(run, fit, pin)
    check(run, effects, locked)
    del effects
    values, menus, doc = direct.prices(run, fit, pin)
    require(doc == locked, "changed physical projection")
    return values, menus, doc


def describe(cell, rows, losses, pairs):
    result = earlier.describe(cell, rows, losses, "cross")
    result["decisions"] = {f"{a} - {b}": baseline.decision(cell, rows, losses, a, b) for a, b in pairs}
    return result


def intervals(family, hit, losses, pairs, *, draws=8192):
    """Family-clustered simultaneous bands over all retained NLL effects per policy."""
    columns = {}
    for a, b in pairs:
        s, f = (losses[a][j] - losses[b][j] for j in (0, 1))
        for k, delta in (("structure", s), ("formula", f), ("total", s + f)):
            columns[f"{a} - {b}", k] = delta[hit]
    matrix = np.column_stack(list(columns.values()))
    ci, bands = round_grade.intervals(family[hit], matrix[..., None], draws=draws)
    result = {}
    for j, (pair, k) in enumerate(columns):
        result.setdefault(pair, {})[k] = dict(
            delta=float(matrix[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=bands[j, 0].tolist()
        )
    return result


def assess(run, fit, pin, role, pairs, *, extra=None, dependencies=()):
    """Open after issuance, optionally adding user-defined diagnostics on the same positions.

    The callback receives the role, two menu objects by policy, prices by
    policy and arm, labels, per-arm decisions and decomposed NLL arrays.
    """
    require(role in event.ROLES, "unsupported raw role")
    tests = comparisons(run, pairs)
    prices, menus, doc = replay(run, fit, pin)
    raw = {p: menus[role][p] for p in direct.POLICIES}
    values = prices[role]
    del prices, menus
    path = event.ROOT / cross.TRIAL / f"{role}_grade.json"
    require(data.digest(path) == references.REFERENCE[role], "changed raw grades")
    old = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(
        owner == old["owners"] == doc["reports"][role]["owners"]
        and old["pin"] == controls.PIN
        and old["fit"] == controls.FIT,
        "wrong raw event owners or controls",
    )
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["family"] == data.sha(labels.family) and old["truth"] == data.sha(labels.truth_key),
        "wrong graded outcomes",
    )
    rows, losses, competing = {}, {}, {}
    for p in direct.POLICIES:
        m = raw[p]
        slot = ladder.target_slots(m, labels)
        rows[p] = common.outcomes(values[p], m, slot)
        losses[p] = audit.costs(m, values[p], slot, rows[p])
        live = m.sid >= 0
        first = m.groups[np.arange(len(slot)), live.argmax(1)]
        competing[p] = np.any(live & (m.groups != first[:, None]), axis=1)
    rr = {f"{p}.{a}": v["rr"] for p, group in rows.items() for a, v in group.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, tests)
    grade.reference(role, labels, points, owner)
    require(
        all(
            abs(points[p + "." + a] - old["prices"][p + "." + a]) < 1e-12
            for p in direct.POLICIES
            for a in ("cross", "repeat", "paired", "hazard")
        ),
        "changed raw reference score",
    )
    a, b = (rows[p]["cross"]["match"] for p in ("products", "full"))
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
    sources = (
        cross,
        baseline,
        controls,
        references,
        common,
        event,
        direct,
        anchored,
        grade,
        judge,
        rank,
        audit,
        ladder,
        earlier,
        prior,
        round_grade,
        *dependencies,
    )
    report = dict(
        owners=owner,
        truth=old["truth"],
        family=old["family"],
        role=role,
        prices=points,
        contrasts=ci,
        reference=references.REFERENCE[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: describe(mask, rows[p], losses[p], pairs) for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        support={
            p: {
                k: describe(mask, rows[p], losses[p], pairs)
                for k, mask in (("multiple", competing[p]), ("at_most_one", ~competing[p]))
                if mask.any()
            }
            for p in direct.POLICIES
        },
        conditional_intervals={
            p: intervals(labels.family, rows[p]["cross"]["match"], losses[p], pairs) for p in direct.POLICIES
        },
        sources={m.__name__: data.digest(m.__file__) for m in sources},
        objective_grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, report)
    if extra is not None:
        report["extra"] = extra(role, raw, values, labels, rows, losses)
    return report
