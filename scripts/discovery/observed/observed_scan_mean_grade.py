"""Measure information from the foreground and assignment branches of one scan reader."""

from __future__ import annotations

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as ranks
from scripts.discovery import observed_cross_scale_rivals as rival
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_objective_grade as common
from scripts.discovery import observed_scan_marks_grade as previous
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_mean_issue as issue
from scripts.discovery.refit_model_data import require

TRIAL = "scan_mean_issue"
FIT = previous.FIT
PIN = "62e876611be65cece970445cae659f7e1d17d3645922d290acf236f3102fa6d6"
REPEATS = ("cross", "repeat", "complete", "erased", "reverse")
STAGES = {
    "mean": ("erased", "quality_scan", "assignments_scan", "mean_scan"),
    "alignment": ("mean_scan", "quality_aligned", "assignments_aligned", "complete"),
    "total": ("erased", "quality_only", "assignments_only", "complete"),
}
RIVALS = (
    issue.PRIMARY,
    ("complete", "mean_owner"),
    ("quality_aligned", "mean_scan"),
    ("assignments_aligned", "mean_scan"),
    ("quality_only", "erased"),
    ("assignments_only", "erased"),
)


def check(run):
    reference = event.trial(previous.TRIAL)
    current, doc = direct.load(run, FIT, PIN)
    old, parent = direct.load(reference, FIT, previous.PIN)
    for arm in REPEATS:
        prior.references(
            current,
            event.arms(run).index(arm),
            old,
            event.arms(reference).index(arm),
            parent["reports"],
            doc["reports"],
        )


def attribute(values):
    """Represent average order-specific changes as differences of bounded scores."""
    result = {}
    for stage, (start, q, a, stop) in STAGES.items():
        for branch, first, last in (("quality", q, a), ("assignments", a, q)):
            result[f"{stage}.{branch}"] = (
                (np.asarray(values[stop]) + values[first]) * 0.5,
                (np.asarray(values[start]) + values[last]) * 0.5,
            )
    return result


def measures(role, labels, rows, losses):
    scores = attribute({k: r["rr"] for k, r in rows.items()})
    loss = attribute({k: np.stack(v) for k, v in losses.items()})
    pairs = tuple((k, k + "_before") for k in scores)

    def flat(columns):
        return {k: v for a, b in pairs for k, v in zip((a, b), columns[a], strict=True)}

    _, rr = ranks.intervals(role, labels.family, labels.cells, flat(scores), pairs)
    costs = common.intervals(labels.family, rows["complete"]["match"], flat(loss), pairs)
    return {a: dict(rr=rr[f"{a} - {b}"], loss=costs[f"{a} - {b}"]) for a, b in pairs}


def pairings(menu, values, labels):
    slot = ladder.target_slots(menu, labels)
    rivals = {}
    for a, b in RIVALS:
        result = rivals[f"{a} - {b}"] = {}
        for axis, (q, items) in rival.pairings(menu, values[b], values[a], slot).items():
            selected = {
                (name, k): v
                for (name, k), v in items.items()
                if name == "physical" and k in ("symmetric", "all")
            }
            result[axis] = {}
            for cell in ("all", "single", "multi"):
                mask = labels.cells[cell][q.owner]
                if mask.any():
                    result[axis][cell] = dict(
                        n=int(mask.sum()), **rival.summarize(selected, mask)["physical"]
                    )
    return rivals


def extra(role, menus, values, labels, rows, losses):
    return dict(
        repeated=REPEATS,
        reference=previous.PIN,
        attribution={p: measures(role, labels, rows[p], losses[p]) for p in direct.POLICIES},
        rivals=pairings(menus["products"], values["products"], labels),
    )


def assess(run, role):
    require(
        role in event.ROLES
        and run.name == TRIAL
        and issue.PAIRS[0] == run.PRIMARY
        and event.arms(run) == issue.MODELS,
        "unexpected scan projection trial",
    )
    check(run)
    result = common.assess(
        run, FIT, PIN, role, issue.PAIRS, extra=extra, dependencies=(previous, issue, rival)
    )
    require(
        len(result["contrasts"]) == 36
        and all(len(x) == 17 for x in result["conditional_intervals"].values()),
        "wrong registered contrast family",
    )
    result["grader"] = data.digest(__file__)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=event.ROLES)
    args = parser.parse_args()
    trial = event.trial(TRIAL)
    with usage.Scope() as scope:
        report = assess(trial, args.role)
    output.report(trial, FIT, PIN, args.role, report, scope)
    for name, x in report["extra"]["attribution"]["products"].items():
        print(name, x["rr"], x["loss"]["total"])
