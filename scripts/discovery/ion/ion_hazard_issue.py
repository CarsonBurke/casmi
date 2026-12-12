"""Frozen count-conditioned likelihoods and controlled chemical interventions."""

from __future__ import annotations

import sys

import torch

from scripts.discovery import cleavage_fit, event_issue, transfer_prior
from scripts.discovery import ion_hazard_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
ARMS = (*TRAIN.ARMS, "erased", *(k + "_joint" for k in TRAIN.ARMS))
COMPARISONS = (
    *((k, "paired") for k in TRAIN.ARMS),
    *((k + "_joint", "paired_joint") for k in TRAIN.ARMS),
    ("environment", "original"),
    ("environment", "erased"),
    ("environment", "reliability"),
    ("reliability", "count"),
    ("environment_joint", "original_joint"),
)
PRIMARY = ("environment", "paired")
Table = TRAIN.Table


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong hazard role")
    return dict(
        schema="casmi.discovery.ion-hazard.issue.v1",
        upstream=cleavage_fit.binding(role),
        fit=fit,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


def corrections(nets, table, ids, cap):
    args = TRAIN.context(table, ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = [nets[k](*args) for k in TRAIN.ARMS]
        erased = nets["environment"](args[0], args[1], None)
    return torch.stack((*effects, erased, *effects)), args[0][0].overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
