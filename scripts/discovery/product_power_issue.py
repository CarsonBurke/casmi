"""Unchanged physical offers and acquisition interventions for power allocation."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from casmi.inverse import product_power as model
from scripts.discovery import cross_formula_issue as frozen
from scripts.discovery import event_fit, event_issue
from scripts.discovery import product_power_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25"
MODELS = (*TRAIN.ARMS, "deleted", "centered", "rotated", "cross")
ARMS = (*MODELS, *(k + "_joint" for k in MODELS))
PRIMARY = ("assisted", "erased")
PAIRS = (
    PRIMARY,
    ("allocated", "erased"),
    ("assisted", "allocated"),
    *((k, "cross") for k in TRAIN.ARMS),
    *(("assisted", k) for k in ("deleted", "centered", "rotated")),
)
COMPARISONS = (*PAIRS, *((a + "_joint", b + "_joint") for a, b in PAIRS))
Table = frozen.Table
EventTable = frozen.EventTable
EVENT_AXES = True
DEPENDENCIES = (frozen, *frozen.DEPENDENCIES)


def binding(fit, role):
    require(role == "receiver", "only signed supplied receiver")
    baseline = frozen.binding(PARENT, role)
    return dict(
        schema="casmi.discovery.product-power.issue.v1",
        upstream=baseline["upstream"],
        fit=fit,
        parent=baseline,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=baseline["shape"],
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(frozen.TRAIN, PARENT)["cross"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    control = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        erased = model.erase(*args)
        power = model.Allocation(physical[1], physical[0][3], controls=True)
        effects = (
            nets["erased"].response(erased, None)[0],
            nets["allocated"].response(erased, power)[0],
            *nets["assisted"].response(erased, power, controls=True),
            control(*args),
        )
    return torch.stack((*effects, *effects)), physical[0][0].overflow | physical[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
