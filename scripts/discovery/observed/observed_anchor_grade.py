"""Evaluate presentations where the primary matched checkpoint is the only required baseline."""

from __future__ import annotations

import json

from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_matched_grade as grade
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def describe(cell, rows, losses, pairs):
    """Name the verifiable primary comparator explicitly, even if there is no cross arm."""
    ref = pairs[0][1]
    result = objective.earlier.describe(cell, rows, losses, ref)
    result["decisions"] = {
        f"{a} - {b}": objective.baseline.decision(cell, rows, losses, a, b) for a, b in pairs
    }
    return result


def assess(run, role, fit, pin, arms, pairs, anchors, reference, *, extra, dependencies):
    require(role in grade.event.ROLES, "development only")
    comparisons = grade.comparisons(run, arms, pairs)
    require(anchors and run.PRIMARY[1] in anchors[0].arms, "missing primary comparator")
    prices, menus, doc = grade.replay(run, fit, pin, anchors)
    policies = grade.direct.POLICIES
    raw = {p: menus[role][p] for p in policies}
    values = prices[role]
    del prices, menus
    initial = anchors[0]
    path = grade.event.ROOT / initial.name / f"{role}_grade.json"
    require(data.digest(path) == reference[role], "changed matched reference grade")
    previous = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(
        owner == previous["owners"] == doc["reports"][role]["owners"]
        and previous["pin"] == initial.pin
        and previous["fit"] == initial.fit,
        "different physical reference",
    )
    heavy = bank.search.ions.values[:, :, 2].max(axis=1) >= 550
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        previous["family"] == data.sha(labels.family) and previous["truth"] == data.sha(labels.truth_key),
        "changed outcome axes",
    )
    slot = {p: ladder.target_slots(raw[p], labels) for p in policies}
    rows = {p: common.outcomes(values[p], raw[p], slot[p]) for p in policies}
    losses = {p: audit.costs(raw[p], values[p], slot[p], rows[p]) for p in policies}
    rr = {f"{p}.{k}": row["rr"] for p in policies for k, row in rows[p].items()}
    point, bands = common.intervals(role, labels.family, labels.cells, rr, comparisons)
    output.reference(role, labels, point, owner)
    require(
        all(
            abs(point[f"{p}.{a}"] - previous["prices"][f"{p}.{a}"]) < 1e-12
            for p in policies
            for a in (*initial.arms, "paired", "hazard")
        ),
        "changed previous score",
    )
    sources = (
        common,
        output,
        judge,
        rank,
        grade,
        objective,
        audit,
        ladder,
        grade.event,
        grade.direct,
        grade.prior,
        grade.anchored,
        grade.geometry,
        grade.rivals,
        grade.round_grade,
        objective.earlier,
        objective.baseline,
        *dependencies,
    )
    report = dict(
        role=role,
        owners=owner,
        family=previous["family"],
        truth=previous["truth"],
        reference=reference[role],
        anchors=[vars(a) for a in anchors],
        primary=list(run.PRIMARY),
        prices=point,
        contrasts=bands,
        draws=8192,
        details={
            k: {p: describe(mask, rows[p], losses[p], pairs) for p in policies}
            for k, mask in dict(labels.cells, heavy_pmz=heavy).items()
            if mask.any()
        },
        conditional_intervals={
            p: objective.intervals(labels.family, rows[p][run.PRIMARY[0]]["match"], losses[p], pairs)
            for p in policies
        },
        protocol=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in sources},
        allow_promotion=False,
    )
    grade.anchored.verify(role, report)
    report["rivals"] = grade.competition(
        raw["products"], values["products"], slot["products"], labels.family, pairs
    )
    report["extra"] = extra(role, raw, values, slot, rows, losses, owner)
    return report
