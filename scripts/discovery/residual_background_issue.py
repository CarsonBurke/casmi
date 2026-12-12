"""Issue a blind physical reader and its two frozen density interventions."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import cross_formula_issue as parent
from scripts.discovery import event_fit, event_issue, transfer_prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import residual_background_fit as TRAIN
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25"
MODELS = (*TRAIN.ARMS, "cross", "repeat")
ARMS = (*MODELS, "without", "erased", *(k + "_joint" for k in MODELS))
PRIMARY = ("chemistry", "cross")
COMPARISONS = (
    PRIMARY,
    ("flat", "cross"),
    ("chemistry", "flat"),
    ("chemistry", "without"),
    ("chemistry", "erased"),
    ("without", "flat"),
    ("cross", "repeat"),
    ("chemistry_joint", "cross_joint"),
    ("flat_joint", "cross_joint"),
    ("chemistry_joint", "flat_joint"),
    ("cross_joint", "repeat_joint"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES)
Table = parent.Table
EventTable = parent.EventTable


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong role")
    return dict(
        schema="casmi.discovery.residual-background.issue.v1",
        upstream=parent.yield_reader_issue.TRAIN.binding(role),
        fit=fit,
        parent=PARENT,
        repeat=parent.PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["cross"]


class _NoMass(TRAIN.make):
    """Keep fitted coarse chemistry but replace every fine mass ratio by one."""

    def ratios(self, one, two, peaks, width, neighbors=None):
        return peaks.new_ones(len(one.hit)), peaks.new_ones(len(two.hit))


@lru_cache(maxsize=1)
@torch.no_grad()
def interventions(chemistry):
    # Instantiate once before CUDA graph capture. Neither intervention
    # mutates the shared live reader or changes any learned coefficients.
    device = next(chemistry.parameters()).device
    without = TRAIN.make("flat")
    erased = _NoMass("flat")
    for net in (without, erased):
        net.to(device).eval()
        net.load_state_dict(chemistry.state_dict(), strict=True)
    return without, erased


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids])
    controls = reference(), parent.reference()
    tests = interventions(nets["chemistry"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[a](*args) for a in TRAIN.ARMS) + tuple(net(*args) for net in controls)
        checks = tuple(net(*args) for net in tests)
    return torch.stack((*effects, *checks, *effects)), physical[0][0].overflow | physical[3].batch.overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
