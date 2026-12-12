"""Issue learned formation responses with matched mass and event opportunities."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import acquisition_hazard_fit as TRAIN
from scripts.discovery import event_fit, event_issue, transfer_prior, yield_reader_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
MODELS = (*TRAIN.ARMS, "repeat")
ARMS = (*MODELS, "erased", *(k + "_joint" for k in MODELS))
PRIMARY = ("scan", "repeat")
COMPARISONS = (
    PRIMARY,
    ("metadata", "repeat"),
    ("bundle", "repeat"),
    ("scan", "bundle"),
    ("scan", "metadata"),
    ("scan", "erased"),
    ("public", "scan"),
    ("public_joint", "scan_joint"),
    ("scan_joint", "repeat_joint"),
    ("public_joint", "repeat_joint"),
    ("scan_joint", "bundle_joint"),
)
Table = TRAIN.Table
EVENT_AXES = True
DEPENDENCIES = (yield_reader_issue, *yield_reader_issue.DEPENDENCIES)


class EventTable(yield_reader_issue.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        self.context = TRAIN.model.cache(self.peaks)


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong acquisition role")
    return dict(
        schema="casmi.discovery.acquisition-hazard.issue.v1",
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
        erased = nets["scan"](*args, erase=True)
        effects = tuple(nets[a](*args) for a in TRAIN.ARMS) + (baseline(*args[:-1]),)
    return torch.stack((*effects, erased, *effects)), overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
