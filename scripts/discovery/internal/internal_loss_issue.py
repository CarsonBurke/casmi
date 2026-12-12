"""Issue matched internal transition and joint product evidence."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import event_fit, event_issue, transfer_prior, yield_reader_issue
from scripts.discovery import internal_loss_fit as TRAIN
from scripts.discovery import path_ladder_table as physical
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
MODELS = (*TRAIN.ARMS, "repeat")
ARMS = (*MODELS, "erased", "reverse", "internal", *(k + "_joint" for k in MODELS))
PRIMARY = ("complete", "repeat")
COMPARISONS = (
    PRIMARY,
    ("condition", "repeat"),
    ("detection", "repeat"),
    ("complete", "condition"),
    ("complete", "detection"),
    ("complete", "erased"),
    ("complete", "reverse"),
    ("complete", "internal"),
    ("public", "complete"),
    ("public_joint", "complete_joint"),
    ("complete_joint", "repeat_joint"),
    ("public_joint", "repeat_joint"),
)
Table = TRAIN.Table


class EventTable(physical.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        self.exposure = TRAIN.model.cache(self.peaks)


EVENT_AXES = True
DEPENDENCIES = (physical, *physical.EVENT_DEPENDENCIES)


def binding(fit, role):
    require(role in event_issue.ROLES, "unexpected transition release")
    return dict(
        schema="casmi.discovery.internal-loss.issue.v1",
        upstream=TRAIN.binding(role),
        fit=fit,
        parent=PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(yield_reader_issue.TRAIN, PARENT)["repeat"]


def corrections(nets, table, ids, cap):
    args, overflow = TRAIN.prepare(table, ids, cap)
    baseline = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args) for a in TRAIN.ARMS) + (baseline(*args[:-3]),)
        checks = tuple(nets["complete"](*args, mode=mode) for mode in ("erased", "reverse", "internal"))
    return torch.stack((*effects, *checks, *effects)), overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
