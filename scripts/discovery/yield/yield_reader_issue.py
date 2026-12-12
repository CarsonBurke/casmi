"""Jointly issue learned observation models and the independently frozen K2 comparator."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import event_fit, event_issue, path_reader_issue, transfer_prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import yield_reader_fit as TRAIN
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
MODELS = (*TRAIN.ARMS, "independent")
ARMS = (*MODELS, "fixed", "isolated", *(k + "_joint" for k in MODELS))
PRIMARY = ("combined", "independent")
COMPARISONS = (
    PRIMARY,
    ("latent", "independent"),
    ("repeat", "independent"),
    ("combined", "latent"),
    ("combined", "repeat"),
    ("combined", "fixed"),
    ("combined", "isolated"),
    ("combined_joint", "independent_joint"),
    ("latent_joint", "independent_joint"),
    ("repeat_joint", "independent_joint"),
)
Table = TRAIN.Table
EVENT_AXES = True
DEPENDENCIES = (path_reader_issue, *path_reader_issue.DEPENDENCIES)


class EventTable(path_reader_issue.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        self.neighbors = TRAIN.model.cache(self.peaks)


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong yield role")
    return dict(
        schema="casmi.discovery.yield.issue.v1",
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
    # Load once in the pre-capture pass, never on the supervised worker.
    return event_fit.models(path_reader_issue.TRAIN, PARENT)["independent"]


def corrections(nets, table, ids, cap):
    args = table.batch(ids, cap)
    neighbors = table.neighbors[ids]
    net = nets["combined"]
    baseline = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        latent = nets["latent"](*args, None)
        repeat = nets["repeat"](*args, neighbors)
        rates = net.rates(*args)
        context = (rates, args[0][3], args[1])
        combined = net.marginal(*context, neighbors)
        fixed = net.marginal(*context, neighbors, fixed=True)
        isolated = net.marginal(*context, None)
        ref = baseline(*args)
    outputs = (latent, repeat, combined, ref)
    invalid = args[0][0].overflow | args[3].batch.overflow
    return torch.stack((*outputs, fixed, isolated, *outputs)), invalid


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
