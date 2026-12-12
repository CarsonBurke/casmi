"""Compare opportunity-weighted likelihoods to the aligned unmodified reader."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import event_fit, event_issue, transfer_prior, yield_reader_issue
from scripts.discovery import path_multiplicity_table as physical
from scripts.discovery import path_orbit_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
MODELS = (*TRAIN.ARMS, "repeat", "mixed")
ARMS = (*MODELS, "erased", *(k + "_joint" for k in MODELS))
PRIMARY = ("resolved", "repeat")
COMPARISONS = (
    PRIMARY,
    ("root", "repeat"),
    ("exponent", "repeat"),
    ("resolved", "exponent"),
    ("resolved", "erased"),
    ("mixed", "resolved"),
    ("mixed", "repeat"),
    ("public", "resolved"),
    ("public_joint", "resolved_joint"),
    ("resolved_joint", "repeat_joint"),
    ("public_joint", "repeat_joint"),
    ("mixed_joint", "repeat_joint"),
)
Table = TRAIN.Table
EventTable = physical.EventTable
EVENT_AXES = True
DEPENDENCIES = (physical, *physical.EVENT_DEPENDENCIES)


def binding(fit, role):
    require(role in event_issue.ROLES, "unexpected multiplicity release")
    return dict(
        schema="casmi.discovery.path-orbit.issue.v1",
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
        resolved, erased, mixed = nets["resolved"](*args, controls=True)
        effects = (
            nets["root"](*args),
            nets["exponent"](*args),
            resolved,
            nets["public"](*args),
            baseline(*args[:-1]),
            mixed,
        )
    return torch.stack((*effects, erased, *effects)), overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
