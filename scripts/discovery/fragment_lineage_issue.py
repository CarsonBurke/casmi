"""Paired ancestry interventions and fixed physical controls on the same offers."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import cooperative_cleavage_issue as parent
from scripts.discovery import event_fit, event_issue, transfer_prior
from scripts.discovery import fragment_lineage_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = TRAIN.ROOT / "issue"
TRIAL = sys.modules[__name__]
PARENT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
MODELS = (*TRAIN.ARMS, "geometry", "like", "factor")
ARMS = (*MODELS, *TRAIN.model.CONTROLS, *(k + "_joint" for k in MODELS))
PRIMARY = ("lineage", "geometry")
COMPARISONS = (
    PRIMARY,
    ("lineage", "like"),
    ("lineage", "factor"),
    ("lineage", "one_step"),
    ("lineage", "exchangeable"),
    ("lineage", "erased"),
    ("lineage_joint", "geometry_joint"),
    ("lineage_joint", "like_joint"),
    ("lineage_joint", "factor_joint"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES, TRAIN.linkage, *TRAIN.linkage.DEPENDENCIES)


class Table(parent.Table):
    def __init__(self, role):
        super().__init__(role)
        TRAIN.linkage.attach(self, role, batch=TRAIN.BATCH)


class EventTable(parent.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        TRAIN.linkage.attach(self, role, virtual=virtual, policy=policy, batch=TRAIN.BATCH)


def binding(fit, role):
    require(role in event_issue.ROLES, "unknown physical role")
    upstream = parent.binding(PARENT, role)["upstream"]
    return dict(
        schema="casmi.discovery.fragment-lineage.issue.v1",
        upstream=dict(**upstream, ancestry=TRAIN.linkage.PINS[role]),
        fit=fit,
        parent=PARENT,
        factor=parent.PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.assemble(table, ids, physical)
    baseline, factor = reference(), parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        value, *interventions = nets["lineage"](*args, controls=True)
        geometry = baseline["geometry"](*args[:-1])
        like = baseline["like"](*args[:-1])
        independent = factor(*args[:-2])
    effects = (value, geometry, like, independent)
    return torch.stack((*effects, *interventions, *effects)), TRAIN.invalid(args)


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
