"""Reissue the exact 40077 factor comparator with three independent matched optimizer trials."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import cleavage_dynamics_fit as TRAIN
from scripts.discovery import conditional_cleavage_issue as parent
from scripts.discovery import event_fit, event_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.cleavage_dynamics_audit import PARENT

ROOT = TRAIN.ROOT / "issue"
TRIAL = sys.modules[__name__]
MODELS = (*TRAIN.ARMS, "factor")
ARMS = (*MODELS, *(k + "_joint" for k in MODELS))
PRIMARY = ("angular", "factor")
COMPARISONS = (
    PRIMARY,
    ("recent", "factor"),
    ("sustain", "recent"),
    ("sustain", "factor"),
    ("angular", "sustain"),
    ("angular_joint", "factor_joint"),
    ("recent_joint", "factor_joint"),
    ("sustain_joint", "recent_joint"),
    ("sustain_joint", "factor_joint"),
    ("angular_joint", "sustain_joint"),
)
EVENT_AXES = True
Table, EventTable = parent.Table, parent.EventTable
DEPENDENCIES = (parent, *parent.DEPENDENCIES)


def binding(fit, role):
    old = parent.binding(PARENT, role)
    return dict(
        schema="casmi.discovery.cleavage-dynamics.issue.v1",
        upstream=old["upstream"],
        fit=fit,
        parent=old,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=old["shape"],
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["factor"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = parent.TRAIN.features(table, ids, physical)
    old = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = (*(nets[a](*args) for a in TRAIN.ARMS), old(*args))
    return torch.stack((*effects, *effects)), physical[0][0].overflow | physical[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
