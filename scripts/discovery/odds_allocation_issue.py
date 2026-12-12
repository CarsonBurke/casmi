"""Blind raw projections of different training losses on the same physical architecture."""

from __future__ import annotations

from functools import lru_cache

import torch

from scripts.discovery import conditional_innovation_issue as previous
from scripts.discovery import event_fit
from scripts.discovery import odds_allocation_fit as TRAIN

PARENT = "cb9f84e3708cc219166b1ba6387a7250511814202dea540fab22794f2322687a"
CONTROLS = ("scalar", "angular")
ARMS = (*TRAIN.ARMS, *CONTROLS)
PRIMARY = ("rank", "scalar")
EVENT_AXES = True
EventTable = previous.EventTable
DEPENDENCIES = (previous, *previous.DEPENDENCIES)


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(previous.TRAIN, PARENT)


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.base.parent.features(table, ids, physical)
    old = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[arm](*args) for arm in TRAIN.ARMS)
        controls = tuple(old[arm](*args) for arm in CONTROLS)
    return torch.stack((*effects, *controls)), TRAIN.base.parent.invalid(args)
