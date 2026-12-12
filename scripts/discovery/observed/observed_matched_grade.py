"""Grade raw physical trials against their immutable matched response tapes."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_cross_scale as geometry
from scripts.discovery import observed_cross_scale_rivals as rivals
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require


@dataclass(frozen=True)
class Anchor:
    name: str
    fit: str
    pin: str
    arms: tuple[str, ...]


def comparisons(run, arms, pairs):
    require(
        pairs[0] == run.PRIMARY
        and event.arms(run) == arms
        and all(x in arms and y in arms and x != y for x, y in pairs),
        "wrong trial arms or pairs",
    )
    tests = [(f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in pairs]
    tests.extend((f"products.{a}", f"full.{a}") for a in run.PRIMARY)
    require(len(tests) == len({frozenset(x) for x in tests}), "duplicate trial contrasts")
    return tuple(tests)


def replay(run, fit, pin, anchors):
    """Verify controls everywhere before opening any reference outcomes."""
    effects, issued = direct.load(run, fit, pin)
    require(anchors and all(t.arms for t in anchors), "missing matched controls")
    for source in anchors:
        previous = event.trial(source.name)
        old, parent = direct.load(previous, source.fit, source.pin)
        for arm in source.arms:
            prior.references(
                effects,
                event.arms(run).index(arm),
                old,
                event.arms(previous).index(arm),
                parent["reports"],
                issued["reports"],
            )
        del old
    del effects
    values, menus, locked = direct.prices(run, fit, pin)
    require(locked == issued, "changed projection after control replay")
    return values, menus, issued


def competition(menu, scores, slot, family, pairs, *, draws=8192):
    """Score both assignments and all isomers in a single fixed ordering.

    The symmetric rival maximizes the larger of the two conditional probabilities,
    so changing the sign of the contrast cannot change the selected alternative.
    """
    g = geometry.Geometry(menu.groups, menu.scores)
    hit = np.flatnonzero(slot < menu.sid.shape[1])
    require((menu.sid[hit, slot[hit]] >= 0).all(), "missing answer")
    index = g.recover(np.arange(len(g.base)))[hit, slot[hit]].astype(np.int64)
    values = {k: scores[k][g.cells] for k in dict.fromkeys(a for pair in pairs for a in pair)}
    report = {}
    for level, span, target, base in (
        ("formula", g.formula, g.structure.index[index], g.mass),
        ("structure", g.structure, index, g.base),
    ):
        q = rivals.exposures(span, hit, target)
        priced = {k: g.structure.total(v) for k, v in values.items()} if level == "formula" else values
        logp = {k: x - span.total(x)[span.index] for k, x in priced.items()}
        changes = {}
        results = {}
        eligible = np.ones(len(q.owner), bool)
        for a, b in pairs:
            k = f"{a} - {b}"
            old, new = priced[b], priced[a]
            selectors = dict(all=None, symmetric=rivals.best(q, np.maximum(logp[a], logp[b])))
            signals = dict(physical=(old - base, new - base), posterior=(old, new))
            measures = rivals.effects(q, selectors, signals)
            results[k] = rivals.summarize(measures, eligible)
            if level == "structure":
                for (metric, policy), x in measures.items():
                    changes[k, metric, policy] = x[:, 1] - x[:, 0]
        if changes:
            matrix = np.column_stack(list(changes.values()))
            ci, limits = round_grade.intervals(family[q.owner], matrix[..., None], draws=draws)
            for j, (k, metric, policy) in enumerate(changes):
                results[k][metric][policy].update(
                    ci95=ci[j, 0].tolist(), simultaneous95=limits[j, 0].tolist()
                )
        report[level] = dict(owners=len(q.owner), pairs=len(q.other), contrasts=results)
    return report


def assess(run, role, fit, pin, arms, pairs, anchors, reference, *, extra, dependencies):
    require(role in event.ROLES, "development only")
    tests = comparisons(run, arms, pairs)
    prices, menus, doc = replay(run, fit, pin, anchors)
    raw = {p: menus[role][p] for p in direct.POLICIES}
    values = prices[role]
    del prices, menus
    source = anchors[0]
    path = event.ROOT / source.name / f"{role}_grade.json"
    require(data.digest(path) == reference[role], "changed signed reference grade")
    previous = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(
        owner == previous["owners"] == doc["reports"][role]["owners"]
        and previous["pin"] == source.pin
        and previous["fit"] == source.fit,
        "different reference issue",
    )
    heavy = bank.search.ions.values[:, :, 2].max(axis=1) >= 550
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        previous["family"] == data.sha(labels.family) and previous["truth"] == data.sha(labels.truth_key),
        "changed acquisition roster",
    )
    rows, losses, slot = {}, {}, {}
    for p, menu in raw.items():
        slot[p] = ladder.target_slots(menu, labels)
        rows[p] = common.outcomes(values[p], menu, slot[p])
        losses[p] = audit.costs(menu, values[p], slot[p], rows[p])
    rr = {f"{p}.{a}": row["rr"] for p, results in rows.items() for a, row in results.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, tests)
    grade.reference(role, labels, points, owner)
    require(
        all(
            abs(points[f"{p}.{a}"] - previous["prices"][f"{p}.{a}"]) < 1e-12
            for p in direct.POLICIES
            for a in (*source.arms, "paired", "hazard")
        ),
        "changed reference credit",
    )
    cells = dict(labels.cells, heavy_pmz=heavy)
    sources = (
        common,
        geometry,
        rivals,
        event,
        direct,
        anchored,
        grade,
        judge,
        rank,
        objective,
        objective.baseline,
        objective.earlier,
        audit,
        ladder,
        prior,
        round_grade,
        *dependencies,
    )
    report = dict(
        owners=owner,
        family=previous["family"],
        truth=previous["truth"],
        role=role,
        reference=reference[role],
        anchors=[vars(x) for x in anchors],
        prices=points,
        contrasts=ci,
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: objective.describe(mask, rows[p], losses[p], pairs) for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        conditional_intervals={
            p: objective.intervals(labels.family, rows[p][run.PRIMARY[0]]["match"], losses[p], pairs)
            for p in direct.POLICIES
        },
        matched_grader=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in sources},
        allow_promotion=False,
    )
    anchored.verify(role, report)
    report["rivals"] = competition(
        raw["products"], values["products"], slot["products"], labels.family, pairs
    )
    report["extra"] = extra(role, raw, values, slot, rows, losses, owner)
    return report
