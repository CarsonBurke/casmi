"""Measure detached physical calibration at fixed observation opportunity."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import event_fit, event_issue, transfer_prior
from scripts.discovery import physical_centers_fit as TRAIN
from scripts.discovery import precision_path_issue as parent
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = TRAIN.ROOT / "issue"
TRIAL = sys.modules[__name__]
PARENT = "bf04fb76261cb14033b614f9aec5d17cb5f31a7e8947d510525159f3db6334fb"
MODELS = (*TRAIN.ARMS, "calibrated", "conditioned", "chemistry", "cross", "repeat")
CHECKS = ("stationary", "unit_width", "zeroed")
ARMS = (*MODELS, *CHECKS, *(k + "_joint" for k in MODELS))
PRIMARY = ("physical", "width")
COMPARISONS = (
    PRIMARY,
    ("physical", "calibrated"),
    ("physical", "conditioned"),
    ("physical", "chemistry"),
    ("physical", "cross"),
    ("width", "calibrated"),
    ("width", "conditioned"),
    *(("physical", k) for k in CHECKS),
    ("physical_joint", "width_joint"),
    ("physical_joint", "calibrated_joint"),
    ("physical_joint", "conditioned_joint"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES)
Table, EventTable = parent.Table, parent.EventTable


def binding(fit, role):
    require(role in event_issue.ROLES, "unknown observation role")
    previous = parent.binding(PARENT, role)
    return dict(
        schema="casmi.discovery.physical-centers.issue.v1",
        upstream=previous["upstream"],
        fit=fit,
        parent=PARENT,
        residual=previous["residual"],
        cross=previous["cross"],
        repeat=previous["repeat"],
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    earlier = event_fit.models(parent.TRAIN, PARENT)
    chemistry = event_fit.models(parent.residual_background_fit, parent.RESIDUAL)["chemistry"]
    return (
        earlier["calibrated"],
        earlier["conditioned"],
        chemistry,
        parent.parent.reference(),
        parent.parent.parent.reference(),
    )


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    context = table.scan_context[ids]
    calibrated, conditioned, chemistry, cross, repeat = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args, context) for a in TRAIN.ARMS)
        effects += (
            calibrated(*args, context),
            conditioned(*args, context),
            chemistry(*args),
            cross(*args),
            repeat(*args),
        )
        controls = tuple(nets["physical"](*args, context, mode=m) for m in CHECKS)
    bad = physical[0][0].overflow | physical[3].batch.overflow
    return torch.stack((*effects, *controls, *effects)), bad


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
