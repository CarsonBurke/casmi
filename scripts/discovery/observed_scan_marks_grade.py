"""Read out scan-mark alignment, complete omission and integrated likelihood controls."""

from __future__ import annotations

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross_scale_rivals as rival
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_objective_grade as common
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import path_scan_table as scan
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "scan_marks_issue"
ARMS = (
    "quality",
    "assignments",
    "complete",
    "marginal",
    "joint_activity",
    "cross",
    "repeat",
    "erased",
    "reverse",
)
FIT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
PIN = "f39eea02b8ca309854bc8c8be6bb2941d38b9a980f0936e68266a16e441a55f9"
PAIRS = (
    ("complete", "cross"),
    ("complete", "repeat"),
    ("assignments", "quality"),
    ("assignments", "cross"),
    ("quality", "cross"),
    ("complete", "assignments"),
    ("complete", "quality"),
    ("complete", "erased"),
    ("complete", "reverse"),
    ("marginal", "cross"),
    ("joint_activity", "marginal"),
    ("joint_activity", "complete"),
    ("joint_activity", "cross"),
)
MECHANISM = (
    ("complete", "cross"),
    ("complete", "erased"),
    ("complete", "reverse"),
    ("marginal", "cross"),
    ("joint_activity", "marginal"),
)


def partition(raw):
    """Support fields are nonnegative BF16, so strict positivity is exact in storage."""
    require(
        raw.ndim == 3 and raw.shape[2] == len(scan.FIELDS) and raw.dtype == np.uint16,
        "wrong scan feature rows",
    )
    count = raw[:, :, scan.FIELDS.index("scan_peaks")]
    direct = raw[:, :, scan.FIELDS.index("omitted_support")]
    require(
        np.all(count < 0x7F80) and np.all(direct < 0x7F80) and not direct[count == 0].any(), "invalid support"
    )
    n = (count > 0).sum(1)
    k = (direct > 0).sum(1)
    return dict(
        none=(n > 0) & (k == 0),
        weak=(k > 0) & (4 * k < n),
        strong=(n > 0) & (4 * k >= n),
        missing=n == 0,
    ), dict(anchors=int(n.sum()), marked=int(k.sum()))


def pairings(menu, values, labels, strata):
    slot = ladder.target_slots(menu, labels)
    result = {}
    for a, b in MECHANISM:
        info = result[f"{a} - {b}"] = {}
        for term, (q, measurements) in rival.pairings(menu, values[b], values[a], slot).items():
            selected = {
                (k, choice): z
                for (k, choice), z in measurements.items()
                if k == "physical" and choice in ("all", "symmetric")
            }
            info[term] = {
                name: dict(
                    owners=int(mask[q.owner].sum()),
                    scores=rival.summarize(selected, mask[q.owner])["physical"],
                )
                for name, mask in strata.items()
                if mask[q.owner].any()
            }
    return result


def extra(role, menus, values, labels, rows, losses):
    doc, columns = scan.columns(role)
    require(
        doc["owners"] == len(labels.family) and role in event.ROLES,
        "wrong acquisition support",
    )
    fields = columns["features"].read()[0]
    groups, counts = partition(fields)
    measure = {}
    for name, mask in groups.items():
        if mask.any():
            measure[name] = {p: common.describe(mask, rows[p], losses[p], PAIRS) for p in rows}
    strata = {
        **groups,
        "all": labels.cells["all"],
        "multi": labels.cells["multi"],
        "single": labels.cells["single"],
    }
    return dict(
        roster=doc["roster"],
        context=getattr(scan.release, role.upper()),
        coverage=counts,
        exposures=measure,
        rivals=pairings(menus["products"], values["products"], labels, strata),
    )


def assess(run, role):
    require(
        run.name == TRIAL and PAIRS[0] == run.PRIMARY and event.arms(run) == ARMS, "wrong acquisition study"
    )
    result = common.assess(
        run, FIT, PIN, role, PAIRS, extra=extra, dependencies=(rival, scan, scan.scan_context)
    )
    require(
        result["owners"] == result["extra"]["roster"]
        and len(result["contrasts"]) == 28
        and all(len(x) == 13 for x in result["conditional_intervals"].values()),
        "wrong registered contrast family",
    )
    result["grader"] = data.digest(__file__)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=event.ROLES)
    args = p.parse_args()
    trial = event.trial(TRIAL)
    with usage.Scope() as scope:
        report = assess(trial, args.role)
    output.report(trial, FIT, PIN, args.role, report, scope)
    for a, b in PAIRS:
        key = f"products.{a} - products.{b}"
        print(key, report["contrasts"][key])
