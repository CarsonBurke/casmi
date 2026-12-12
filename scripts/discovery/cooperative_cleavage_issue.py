"""Compare joint bond propensities and fixed single-model interventions."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import conditional_cleavage_issue as parent
from scripts.discovery import cooperative_cleavage_fit as TRAIN
from scripts.discovery import (
    event_fit,
    event_issue,
    path_scan_table,
    scan_marks_issue,
    trajectory_site_issue,
    transfer_prior,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = TRAIN.ROOT / "issue"
TRIAL = sys.modules[__name__]
PARENT = "e26ff494cc581d145b9c49cca6fcf9d608655fc7a374b18f9646a71efad4495d"
MODELS = (*TRAIN.ARMS, "factor", "cross")
ARMS = (*MODELS, "independent", "local", "no_span", *(k + "_joint" for k in MODELS))
PRIMARY = ("affinity", "geometry")
COMPARISONS = (
    PRIMARY,
    ("geometry", "factor"),
    ("affinity", "factor"),
    ("affinity", "like"),
    ("affinity", "mark"),
    ("affinity", "independent"),
    ("affinity", "local"),
    ("affinity", "no_span"),
    ("affinity", "cross"),
    ("affinity_joint", "geometry_joint"),
    ("geometry_joint", "factor_joint"),
    ("affinity_joint", "factor_joint"),
    ("affinity_joint", "cross_joint"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES, trajectory_site_issue, *trajectory_site_issue.DEPENDENCIES)


class Table(trajectory_site_issue.Table):
    def __init__(self, role):
        super().__init__(role)
        path_scan_table.attach(self, role)
        self.proof["scan_context"] = getattr(path_scan_table.release, role.upper())
        parent.TRAIN.extend(self, role)


class EventTable(trajectory_site_issue.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        path_scan_table.attach(self, role, virtual, policy=policy)
        parent.TRAIN.extend(self, role, virtual)


def binding(fit, role):
    require(role in event_issue.ROLES, "invalid measured role")
    upstream = parent.binding(PARENT, role)["upstream"]
    return dict(
        schema="casmi.discovery.cooperative-cleavage.issue.v1",
        upstream=dict(**upstream, chemistry=trajectory_site_issue.TRAIN.PINS[role]),
        fit=fit,
        parent=PARENT,
        cross=scan_marks_issue.PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["factor"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.features(table, ids, physical)
    factor, cross = reference(), scan_marks_issue.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args) for a in TRAIN.ARMS)
        effects += (factor(*args[:-1]), cross(*args[:5]))
        checks = tuple(nets["affinity"](*args, mode=m) for m in ("independent", "local", "no_span"))
    return torch.stack((*effects, *checks, *effects)), TRAIN.invalid(args)


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
