"""Retain exact earlier chemical controls and expose both measurement interventions."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import cross_formula_issue as parent
from scripts.discovery import event_fit, event_issue, path_scan_table, transfer_prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_marks_fit as TRAIN
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25"
MODELS = (*TRAIN.ARMS, "cross", "repeat")
ARMS = (*MODELS, "erased", "reverse", *(k + "_joint" for k in MODELS))
PRIMARY = ("complete", "cross")
COMPARISONS = (
    PRIMARY,
    ("assignments", "cross"),
    ("quality", "cross"),
    ("complete", "assignments"),
    ("complete", "quality"),
    ("complete", "reverse"),
    ("complete", "erased"),
    ("joint_activity", "marginal"),
    ("joint_activity", "complete"),
    ("marginal", "cross"),
    ("complete_joint", "cross_joint"),
    ("joint_activity_joint", "cross_joint"),
    ("joint_activity_joint", "marginal_joint"),
    ("complete", "repeat"),
)
EVENT_AXES = True
DEPENDENCIES = (path_scan_table, *path_scan_table.EVENT_DEPENDENCIES, parent, *parent.DEPENDENCIES)


class Table(parent.Table):
    def __init__(self, role):
        super().__init__(role)
        path_scan_table.attach(self, role)
        self.proof = dict(self.proof, scan_context=getattr(path_scan_table.release, role.upper()))


class EventTable(parent.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        path_scan_table.attach(self, role, virtual, policy=policy)


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong measured role")
    return dict(
        schema="casmi.discovery.scan-marks.issue.v1",
        upstream=dict(
            **parent.yield_reader_issue.TRAIN.binding(role),
            scan_context=getattr(path_scan_table.release, role.upper()),
        ),
        fit=fit,
        parent=PARENT,
        repeat=parent.PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["cross"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    context = table.scan_context[ids]
    baseline, earlier = reference(), parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args, context) for a in TRAIN.ARMS)
        effects += (baseline(*args), earlier(*args))
        checks = tuple(nets["complete"](*args, context, mode=m) for m in ("erased", "reverse"))
    return torch.stack((*effects, *checks, *effects)), physical[0][0].overflow | physical[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
