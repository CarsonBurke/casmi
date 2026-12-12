"""Matched calibration and conditional-density interventions across raw menus."""

from __future__ import annotations

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_cross_scale as origin
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_matched_grade as grade
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_physical_resolve as physical
from scripts.discovery import observed_residual_clips as clips
from scripts.discovery import observed_residual_grade as previous
from scripts.discovery import observed_scan_marks_grade as marks
from scripts.discovery import observed_two_channel_issue as second
from scripts.discovery import observed_withheld_grade as base
from scripts.discovery import path_scan_table as scan
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "precision_path_issue"
FIT = "bf04fb76261cb14033b614f9aec5d17cb5f31a7e8947d510525159f3db6334fb"
PIN = "93d116234bb55dae36089c25d69a58bd7ae39297afbf4faf39553dc58baedce8"
REFERENCE = {
    "history": "50bb0a6ae5d7a276c82ed1e3882c082060d90bd4283d0c45e573a026768211ef",
    "prospective": "4c5119639b32baebf949555953702115d7ea9f98130a0dcde9dc394627b7c5d7",
}
ANCHORS = (
    grade.Anchor(previous.TRIAL, previous.FIT, previous.PIN, ("chemistry", "cross", "repeat")),
    grade.Anchor(marks.TRIAL, marks.FIT, marks.PIN, ("complete", "quality", "cross", "repeat")),
    grade.Anchor(cross.TRIAL, origin.FIT, origin.PIN, ("cross", "repeat")),
    grade.Anchor("yield_reader_issue", base.PARENT_FIT, base.PARENT, ("repeat",)),
)
ARMS = (
    "conditioned",
    "calibrated",
    "chemistry",
    "complete",
    "quality",
    "cross",
    "repeat",
    "zeroed",
    "erased",
    "surviving",
    "without",
)
PAIRS = (
    *(("calibrated", x) for x in ("chemistry", "complete", "quality", "conditioned")),
    ("conditioned", "chemistry"),
    ("conditioned", "complete"),
    *(("calibrated", x) for x in ("cross", "repeat", "zeroed", "erased", "surviving", "without")),
    ("conditioned", "quality"),
    ("surviving", "zeroed"),
)
CENSUS = {
    "history": {"full": (5, 378), "products": (7, 383)},
    "prospective": {"full": (20, 1218), "products": (21, 1265)},
}


def displacement(raw):
    """Decode signed BF16 and compute RMS only over anchors with positive recurrence."""
    require(
        raw.dtype == np.uint16 and raw.ndim == 3 and raw.shape[-1] == len(scan.FIELDS), "bad scan context"
    )

    def get(field):
        bits = raw[:, :, scan.FIELDS.index(field)].astype(np.uint32) << 16
        return bits.view(np.float32).astype(np.float64)

    support, shift = get("corrected_support"), get("predicted_shift")
    require(
        np.isfinite(support).all()
        and np.isfinite(shift).all()
        and (support >= 0).all()
        and not shift[support == 0].any(),
        "bad recurrence",
    )
    count = (support > 0).sum(1)
    rms = np.sqrt(np.square(shift).sum(1) / np.maximum(count, 1))
    active = rms > 0
    median = float(np.median(rms[active])) if active.any() else 0.0
    return dict(no_shift=~active, low=active & (rms <= median), high=rms > median), median


def censor(v):
    b = second.load(v.role, v.policy, v)
    routes, slots, _, _ = clips.census(
        v.index, v.channel, v.owner, len(v.source.owners), v.hit_off, v.hits, b.off, b.hits
    )
    require(
        (int(routes.sum()), int(routes[:, :, 1:].sum())) == clips.REFERENCE[v.role][v.policy]
        and not routes[:, 1, 1:].any()
        and not routes[:, :, 3].any(),
        "shifted censoring",
    )
    mask = v.restore(slots[:, 1].reshape(v.index.shape)) > 0
    require((mask.any(1).sum(), mask.sum()) == CENSUS[v.role][v.policy], "different censored supports")
    return mask


def surviving(scores, mask, slot):
    hit = slot < mask.shape[1]
    idx = np.flatnonzero(hit)
    target = np.zeros(len(slot), bool)
    target[idx] = mask[idx, slot[idx]]
    diff = np.abs(scores["surviving"] - scores["calibrated"])
    changed = diff > 0
    outside = changed & ~mask
    return dict(
        owners=int(mask.any(1).sum()),
        slots=int(mask.sum()),
        truths=int(target.sum()),
        changes=int(changed.sum()),
        changed_owners=int(changed.any(1).sum()),
        changed_truths=int((target[idx] & changed[idx, slot[idx]]).sum()),
        exterior=int(outside.sum()),
        exterior_owners=int(outside.any(1).sum()),
        max_inside=float(diff[mask].max(initial=0)),
        max_outside=float(diff[~mask].max(initial=0)),
    )


def extra(role, menus, values, slot, rows, losses, owner):
    report, columns = scan.columns(role)
    require(report["roster"] == owner, "wrong displacement roster")
    groups, median = displacement(columns["features"].read()[0])
    views = physical.load(role)
    out = dict(median=median, scan=getattr(scan.release, role.upper()))
    for p, m in menus.items():
        v = views.pop(p)
        require(
            data.sha(v.source.owners) == owner and np.array_equal(v.sid[v.source.index], m.sid),
            "different physical support",
        )
        mask = censor(v)
        intervals = dict(groups, censored=mask.any(1), uncensored=~mask.any(1))
        out[p] = dict(
            survival=surviving(values[p], mask, slot[p]),
            cells={
                k: objective.describe(h, rows[p], losses[p], PAIRS) for k, h in intervals.items() if h.any()
            },
        )
        del v
    return out


def assess(run, role):
    require(run.name == TRIAL, "wrong calibration trial")
    doc = grade.assess(
        run,
        role,
        FIT,
        PIN,
        ARMS,
        PAIRS,
        ANCHORS,
        REFERENCE,
        extra=extra,
        dependencies=(cross, previous, clips, marks, physical, second, base, scan, scan.scan_context),
    )
    require(len(doc["contrasts"]) == 30, "wrong exposure contrasts")
    doc["grader"] = data.digest(__file__)
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.role)
    output.report(run, FIT, PIN, args.role, result, scope)
    for p in ("products", "full"):
        key = f"{p}.calibrated - {p}.chemistry"
        print(key, result["contrasts"][key], result["extra"][p]["survival"])
