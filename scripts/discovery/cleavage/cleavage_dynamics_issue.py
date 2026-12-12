"""Reissue the exact 40077 factor comparator with three independent matched optimizer trials."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import cleavage_base, event_fit, event_issue
from scripts.discovery import cleavage_dynamics_fit as TRAIN
from scripts.discovery import conditional_cleavage_issue as parent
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
CONTROL = {
    "receiver": "3921f815279b569ec04dfad2198f52b961e839c8228a073848736884490d8a75",
    "historical": "ec1de99e23160914c3fb7f3d3d511a1c2ad7441334ea15a7b5d84266b1ce6480",
}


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


def grade_checks(tape, base, valid):
    """Require byte-identical scores for every control candidate before grading."""
    (role,) = [k for k in CONTROL if cleavage_base.pin(k) == base.sha256]
    before = parent.load(CONTROL[role], PARENT, role)
    data.require(before.menu == tape.menu == base.menu, "different control roles")
    hashes = {}
    for arm in ("factor", "factor_joint"):
        current = tape.logits[tape.arms.index(arm)]
        previous = before.logits[before.arms.index(arm)]
        hashes[arm] = data.sha(current)
        data.require(current.shape == valid.shape and hashes[arm] == data.sha(previous), "changed control")
    return dict(control=CONTROL[role], scores=hashes)


if __name__ == "__main__":
    event_issue.main(TRIAL)
