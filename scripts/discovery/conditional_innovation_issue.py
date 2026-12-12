"""Emit raw physical increments before applying restored-menu conditional corrections."""

from __future__ import annotations

from functools import lru_cache

import torch

from scripts.discovery import conditional_innovation_fit as TRAIN
from scripts.discovery import cooperative_cleavage_issue as previous
from scripts.discovery import event_fit

PARENT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
ARMS = (*TRAIN.ARMS, "like")
PRIMARY = ("conditional", "angular")
EVENT_AXES = True
EventTable = previous.EventTable
DEPENDENCIES = (previous, *previous.DEPENDENCIES)


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(previous.TRAIN, PARENT)["like"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.parent.features(table, ids, physical)
    baseline = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = tuple(nets[arm](*args) for arm in TRAIN.ARMS)
        return torch.stack((*effects, baseline(*args))), TRAIN.parent.invalid(args)
