"""Evaluate topology and posterior objectives at fixed K1 and K2 geometry."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import event_fit, event_issue, transfer_prior, yield_reader_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import withheld_ion_fit as TRAIN
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
MODELS = (*TRAIN.ARMS, "repeat")
ARMS = (*MODELS, "erased", *(k + "_joint" for k in MODELS))
PRIMARY = ("topology", "repeat")
COMPARISONS = (
    PRIMARY,
    ("global_pool", "repeat"),
    ("topology", "global_pool"),
    ("topology", "erased"),
    ("sharp", "topology"),
    ("smooth", "topology"),
    ("smooth", "sharp"),
    ("sharp", "repeat"),
    ("smooth", "repeat"),
    ("topology_joint", "repeat_joint"),
    ("global_pool_joint", "repeat_joint"),
    ("smooth_joint", "topology_joint"),
    ("sharp_joint", "topology_joint"),
)
Table = TRAIN.Table
EventTable = yield_reader_issue.EventTable
EVENT_AXES = True
DEPENDENCIES = (yield_reader_issue, *yield_reader_issue.DEPENDENCIES)


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong withheld-ion role")
    return dict(
        schema="casmi.discovery.withheld-ion.issue.v1",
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
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    baseline = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        topology, erased = nets["topology"](*args, controls=True)
        effects = (
            nets["global_pool"](*args),
            topology,
            nets["sharp"](*args),
            nets["smooth"](*args),
            baseline(*args),
        )
    return torch.stack((*effects, erased, *effects)), args[0][0].overflow | args[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
