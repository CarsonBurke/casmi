"""Blind precision issuer, exact earlier readers and frozen interventions."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import event_fit, event_issue, residual_background_fit, transfer_prior
from scripts.discovery import precision_path_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_marks_issue as parent
from scripts.discovery.refit_model_data import require

ROOT = TRAIN.ROOT / "issue"
TRIAL = sys.modules[__name__]
PARENT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
RESIDUAL = "088cbd3f9428179545f5caf197394633fd177bc9442f981a6256ed81da0d7fe5"
MODELS = (*TRAIN.ARMS, "chemistry", "complete", "quality", "cross", "repeat")
CHECKS = ("zeroed", "erased", "surviving", "without")
ARMS = (*MODELS, *CHECKS, *(k + "_joint" for k in MODELS))
PRIMARY = ("calibrated", "chemistry")
COMPARISONS = (
    PRIMARY,
    ("calibrated", "complete"),
    ("calibrated", "quality"),
    ("calibrated", "conditioned"),
    ("conditioned", "chemistry"),
    ("conditioned", "complete"),
    ("calibrated", "cross"),
    ("calibrated", "repeat"),
    *(("calibrated", k) for k in CHECKS),
    ("calibrated_joint", "chemistry_joint"),
    ("calibrated_joint", "complete_joint"),
    ("calibrated_joint", "conditioned_joint"),
    ("calibrated_joint", "cross_joint"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES, residual_background_fit)
Table, EventTable = parent.Table, parent.EventTable


def binding(fit, role):
    require(role in event_issue.ROLES, "invalid measured role")
    return dict(
        schema="casmi.discovery.precision-path.issue.v1",
        upstream=parent.binding(PARENT, role)["upstream"],
        fit=fit,
        parent=PARENT,
        residual=RESIDUAL,
        cross=parent.PARENT,
        repeat=parent.parent.PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    scan = event_fit.models(parent.TRAIN, PARENT)
    chemistry = event_fit.models(residual_background_fit, RESIDUAL)["chemistry"]
    return chemistry, scan["complete"], scan["quality"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    context = table.scan_context[ids]
    chemistry, complete, quality = reference()
    cross, repeat = parent.reference(), parent.parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args, context) for a in TRAIN.ARMS)
        effects += (chemistry(*args), complete(*args, context), quality(*args, context))
        effects += (cross(*args), repeat(*args))
        controls = tuple(nets["calibrated"](*args, context, mode=m) for m in CHECKS)
    bad = physical[0][0].overflow | physical[3].batch.overflow
    return torch.stack((*effects, *controls, *effects)), bad


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
