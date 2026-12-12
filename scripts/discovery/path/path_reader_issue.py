"""Score ordered drawings under a physical posterior over competing fragmentation routes."""

from __future__ import annotations

import sys

import torch

from scripts.discovery import event_issue, observed_two_channel, observed_two_channel_issue, transfer_prior
from scripts.discovery import path_reader_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
ARMS = (
    "independent",
    "coupled",
    "no_ring",
    "no_chain",
    "no_pairs",
    "flip",
    "independent_joint",
    "coupled_joint",
)
COMPARISONS = (
    ("coupled", "paired"),
    ("independent", "paired"),
    ("coupled", "independent"),
    ("coupled", "no_ring"),
    ("coupled", "no_chain"),
    ("coupled", "no_pairs"),
    ("coupled", "flip"),
    ("coupled_joint", "paired_joint"),
    ("independent_joint", "paired_joint"),
    ("coupled_joint", "independent_joint"),
)
PRIMARY = ("coupled", "paired")
Table = TRAIN.Table
EVENT_AXES = True
DEPENDENCIES = (observed_two_channel, observed_two_channel_issue)


class EventTable(TRAIN.Physical):
    """Complete raw product assignments follow the signed virtual owner map."""

    def __init__(self, virtual, *, role, policy):
        two = observed_two_channel.load(role, policy, bridge=virtual)
        super().__init__(virtual, two, virtual.sites)


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong role")
    return dict(
        schema="casmi.discovery.path.issue.v1",
        upstream=TRAIN.binding(role),
        fit=fit,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


def corrections(nets, table, ids, cap):
    args = table.batch(ids, cap)
    coupled = nets["coupled"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        one = nets["independent"](*args)
        two = coupled(*args)
        ring = coupled(*args, remove="ring")
        chain = coupled(*args, remove="chain")
        solo = coupled(*args, remove="all")
        flip = coupled(*args, flip=True)
    invalid = args[0][0].overflow | args[3].batch.overflow
    return torch.stack((one, two, ring, chain, solo, flip, one, two)), invalid


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
