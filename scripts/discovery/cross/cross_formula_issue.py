"""Issue independently fitted raw-choice energies on unchanged evaluation menus."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import cross_formula_fit as TRAIN
from scripts.discovery import event_fit, event_issue, transfer_prior, yield_reader_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
MODELS = (*TRAIN.ARMS, "integrated", "repeat")
ARMS = (*MODELS, *(k + "_joint" for k in MODELS))
PRIMARY = ("cross", "repeat")
COMPARISONS = (
    PRIMARY,
    ("restricted", "repeat"),
    ("cross", "restricted"),
    ("cross", "blind"),
    ("outside", "cross"),
    ("separated", "cross"),
    ("integrated", "separated"),
    ("cross_joint", "repeat_joint"),
    ("restricted_joint", "repeat_joint"),
    ("cross_joint", "restricted_joint"),
    ("outside_joint", "cross_joint"),
    ("cross_joint", "blind_joint"),
    ("separated_joint", "cross_joint"),
    ("integrated_joint", "separated_joint"),
)


# These supplied supports use the original evaluation geometry. Only the
# training path is replaced by the new out-of-fold raw competitor release.
class Table(TRAIN.path_device.Table):
    def __init__(self, role):
        super().__init__(role)
        self.neighbors = TRAIN.yield_reader.cache(self.peaks)


EventTable = yield_reader_issue.EventTable
EVENT_AXES = True
DEPENDENCIES = (yield_reader_issue, *yield_reader_issue.DEPENDENCIES)


def binding(fit, role):
    require(role in event_issue.ROLES, "invalid evaluation role")
    return dict(
        schema="casmi.discovery.cross-formula.issue.v1",
        upstream=yield_reader_issue.TRAIN.binding(role),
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
        nominal, contrast = nets["separated"].response(*args).unbind(0)
        effects = tuple(nominal if a == "separated" else nets[a](*args) for a in TRAIN.ARMS)
        # Unshifted absolute chemical energies on every virtual row. Never
        # integrate the relative formula odds before restoring other carriers.
        effects += (nominal + contrast, baseline(*args))
    return torch.stack((*effects, *effects)), physical[0][0].overflow | physical[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
