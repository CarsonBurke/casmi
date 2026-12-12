"""Test directed update, conditional chemistry and correspondence at fixed weights."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import conditional_cleavage_fit as TRAIN
from scripts.discovery import event_fit, event_issue, path_ladder_virtual, transfer_prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_marks_issue as parent
from scripts.discovery.refit_model_data import require

ROOT = TRAIN.ROOT / "issue"
TRIAL = sys.modules[__name__]
PARENT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
MODELS = (*TRAIN.ARMS, "quality", "cross")
ARMS = (*MODELS, "reverse", "static", "erased", *(k + "_joint" for k in MODELS))
PRIMARY = ("posterior", "quality")
COMPARISONS = (
    PRIMARY,
    ("factor", "quality"),
    ("raw", "quality"),
    ("internal", "quality"),
    ("posterior", "factor"),
    ("posterior", "raw"),
    ("posterior", "internal"),
    ("posterior", "rich"),
    ("posterior", "reverse"),
    ("posterior", "static"),
    ("posterior", "erased"),
    ("posterior", "cross"),
    ("posterior_joint", "quality_joint"),
    ("posterior_joint", "raw_joint"),
    ("posterior_joint", "cross_joint"),
    ("rich_joint", "quality_joint"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES, path_ladder_virtual, *path_ladder_virtual.EVENT_DEPENDENCIES)


class Table(parent.Table):
    def __init__(self, role):
        super().__init__(role)
        TRAIN.extend(self, role)


class EventTable(parent.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        TRAIN.extend(self, role, virtual)


def binding(fit, role):
    require(role in event_issue.ROLES, "invalid measured role")
    upstream = parent.binding(PARENT, role)["upstream"]
    return dict(
        schema="casmi.discovery.conditional-cleavage.issue.v1",
        upstream=dict(**upstream, moments=path_ladder_virtual.PIN, primary=path_ladder_virtual.PRIMARY),
        fit=fit,
        parent=PARENT,
        cross=parent.PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["quality"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.features(table, ids, physical)
    quality, cross = reference(), parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args) for a in TRAIN.ARMS)
        effects += (quality(*args[:6]), cross(*args[:5]))
        interventions = tuple(nets["posterior"](*args, mode=m) for m in ("reverse", "static", "erased"))
    return torch.stack((*effects, *interventions, *effects)), physical[0][0].overflow | physical[
        3
    ].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
