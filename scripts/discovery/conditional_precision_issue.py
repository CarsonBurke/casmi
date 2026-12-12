"""Supply within-menu precision only on archive rows, with matched physical controls.

For true cross-formula odds use conditional_precision_raw. Do not use this
one-group diagnostic to serve heterogeneous formula lists.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import conditional_precision_fit as TRAIN
from scripts.discovery import event_fit, event_issue, transfer_prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_marks_issue as parent
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
MODELS = (*TRAIN.ARMS, "quality", "erased", "exchange")
ARMS = (*MODELS, *(k + "_joint" for k in MODELS))
PRIMARY = ("stability", "quality")
PAIRS = (
    PRIMARY,
    ("shared", "quality"),
    ("separate", "quality"),
    ("separate", "shared"),
    ("stability", "separate"),
    ("stability", "erased"),
    ("stability", "exchange"),
)
COMPARISONS = (*PAIRS, *((a + "_joint", b + "_joint") for a, b in PAIRS))
Table = parent.Table
EventTable = parent.EventTable


def binding(fit, role):
    require(role in event_issue.ROLES, "wrong archive population")
    return dict(
        schema="casmi.discovery.conditional-precision.supply.v1",
        upstream=parent.binding(PARENT, role)["upstream"],
        fit=fit,
        parent=PARENT,
        reference=data.digest(parent.__file__),
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        within_menu_only=True,
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["quality"]


def measurements(nets, table, ids, cap):
    """Return all uncalibrated channels in the common measurement order."""
    physical = table.batch(ids, cap)
    args = (*physical, table.neighbors[ids], table.scan_context[ids])
    old = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = tuple(nets[k](*args) for k in TRAIN.ARMS)
        quality = old(*args)
    return raw, quality, physical[0][0].overflow | physical[3].batch.overflow


def within(nets, raw, quality, valid):
    # One competition only. The conditional power does not depend on the
    # additive prior. This keeps issued physical changes identical across
    # joint and transfer. The offered historical groups can be heterogeneous.
    groups = TRAIN.model.layout(valid.to(torch.int32) - 1)
    values = []
    for name, x in zip(TRAIN.ARMS, raw, strict=True):
        controls = nets[name].powers(groups, x)
        values.append(groups.gather(controls.within) * x[0])
    erased = raw[-1][0]
    values.extend((quality, erased, controls.formula * erased))
    return torch.stack((*values, *values))


def corrections(nets, table, ids, cap):
    raw, quality, error = measurements(nets, table, ids, cap)
    return within(nets, raw, quality, torch.isfinite(table.prior[ids])), error


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
