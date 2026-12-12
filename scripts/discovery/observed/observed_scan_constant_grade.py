"""Test whether FIT-wide projection offsets recover measured foreground information."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_bridge_issue, observed_bridge_release
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_objective_grade as common
from scripts.discovery import observed_scan_marks_grade as marks
from scripts.discovery import observed_scan_mean_grade as means
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import path_scan_table as scan
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_constant_issue as issue
from scripts.discovery.refit_model_data import require

TRIAL = "scan_constant_issue"
FIT = issue.constants.FIT
PIN = "3a925c7298aa2d7d17a721f739de908cccc01e2d08c414cee3edd4c92cdb2cca"
PARENTS = ((marks, ("quality", "complete", "erased", "cross", "repeat")), (means, ("mean_owner",)))
SCALARS = (
    ("complete", "erased", "scaled", "exposure_scaled"),
    ("quality", "quality_erased", "quality_scaled", "quality_exposure"),
)


def lengths(role, owner_hash):
    """Use original exposures. No candidate conditioning can change the scan count."""
    require(role in event.ROLES, "unavailable measurements")
    root = observed_bridge_issue.ROOT / role
    receipt = root / "receipt.json"
    require(data.digest(receipt) == observed_bridge_release.PINS[role], "different observations")
    path = root / "values.npy"
    require(data.digest(path) == json.loads(receipt.read_text())["files"]["values"], "wrong exposure")
    raw = np.load(path, allow_pickle=False)
    doc, _ = scan.columns(role)
    require(
        doc["roster"] == owner_hash
        and data.sha(raw) == doc["values"]
        and raw.shape == (doc["owners"], 96, 16),
        "wrong measurement addresses",
    )
    active = raw[..., 2] > 0
    n = raw[:, 0, 9].astype(np.int32)
    k = active.sum(1)
    require(
        np.array_equal(n > 0, k > 0)
        and np.array_equal(raw[..., 9][active], np.repeat(n, k))
        and int(n.sum()) == doc["scans"],
        "changed scan counts",
    )
    return n, k


def verify_scales(raw, n, groups):
    band = np.where(n > 0, np.searchsorted(issue.constants.LIMITS, n) + 1, 0)
    for model, erased, fixed, by_n in SCALARS:
        ratios = np.array(
            [groups[key]["moments"][model]["scale"] for key in ("all", *issue.constants.CELLS)],
            dtype=np.float32,
        )
        base = raw[issue.ARMS.index(erased)]
        for arm, factor in ((fixed, ratios[0]), (by_n, ratios[band, None])):
            require(np.array_equal(raw[issue.ARMS.index(arm)], base * factor), "wrong attenuation")


def check(run):
    fit = issue.constants.load(issue.PIN)
    raw, doc = direct.load(run, FIT, PIN)
    exposures = {}
    for role in event.ROLES:
        n, k = lengths(role, doc["reports"][role]["owners"])
        for policy in direct.POLICIES:
            verify_scales(raw[role][policy], n, fit["groups"])
        exposures[role] = n, k
    for source, arms in PARENTS:
        previous = event.trial(source.TRIAL)
        old, parent = direct.load(previous, FIT, source.PIN)
        for arm in arms:
            prior.references(
                raw,
                issue.ARMS.index(arm),
                old,
                event.arms(previous).index(arm),
                parent["reports"],
                doc["reports"],
            )
    return exposures


def size(family, weights):
    """Kish effective owner and family counts. Zero-weight entries are outside the cell."""
    weights = np.asarray(weights, float)
    require(
        weights.shape == family.shape and np.all(weights >= 0) and weights.sum() > 0,
        "empty or invalid population",
    )
    grouped = np.bincount(np.unique(family, return_inverse=True)[1], weights)
    return dict(
        families=int((grouped > 0).sum()),
        effective_owners=float(weights.sum() ** 2 / (weights @ weights)),
        effective_families=float(grouped.sum() ** 2 / (grouped @ grouped)),
    )


def describe(exposures, role, labels, rows, losses):
    n, k = exposures[role]
    band = np.searchsorted(issue.constants.LIMITS, n)
    group = dict(all=np.ones(len(n), bool), empty=n == 0)
    group.update({name: (n > 0) & (band == i) for i, name in enumerate(issue.constants.CELLS)})
    require(np.all(np.sum(list(group.values())[1:], axis=0) == 1), "wrong exposure partition")
    weights = np.ones(len(n))
    if role == "history":
        a, b = (labels.cells[j] for j in ("v13_C1C2", "c3"))
        weights = 0.85 * a / a.sum() + 0.15 * b / b.sum()
    cells = {}
    for name, mask in group.items():
        if mask.any():
            cells[name] = dict(
                owners=int(mask.sum()),
                scans=int(n[mask].sum()),
                anchors=int(k[mask].sum()),
                equal=size(labels.family, mask),
                pooled=size(labels.family, k * mask) if k[mask].sum() else None,
                exact=size(labels.family, weights * mask),
                scores={
                    p: common.earlier.describe(mask, rows[p], losses[p], "global_projection")["scores"]
                    for p in direct.POLICIES
                },
            )
    return dict(
        cells=cells,
        fit=issue.PIN,
        controls={m.PIN: arms for m, arms in PARENTS},
        measurements=observed_bridge_release.PINS[role],
        scan=getattr(scan.release, role.upper()),
    )


def assess(run, role):
    require(
        role in event.ROLES
        and run.name == TRIAL
        and issue.PAIRS[0] == run.PRIMARY
        and event.arms(run) == issue.ARMS,
        "unexpected foreground intervention",
    )
    exposures = check(run)

    def extra(role, menus, values, labels, rows, losses):
        return describe(exposures, role, labels, rows, losses)

    result = common.assess(
        run,
        FIT,
        PIN,
        role,
        issue.PAIRS,
        extra=extra,
        dependencies=(marks, means, issue, scan, issue.constants),
    )
    require(
        len(result["contrasts"]) == 44
        and all(len(x) == 21 for x in result["conditional_intervals"].values()),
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
    for a, b in issue.PAIRS:
        pair = f"products.{a} - products.{b}"
        print(pair, report["contrasts"][pair])
