"""Check co-activation against per-measurement evidence at matched chemistry."""

from __future__ import annotations

from functools import lru_cache

import torch

from scripts.discovery import concerted_fragmentation_fit as TRAIN
from scripts.discovery import conditional_innovation_issue as previous
from scripts.discovery import event_fit

PARENT = "cb9f84e3708cc219166b1ba6387a7250511814202dea540fab22794f2322687a"
CONTROLS = ("scalar",)
ARMS = (*TRAIN.ARMS, "bonds_erased", "products_erased", *CONTROLS)
PRIMARY = ("products", "scalar")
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
        erased = tuple(nets[arm](*args, mode="erased") for arm in TRAIN.ARMS)
        controls = tuple(old[arm](*args) for arm in CONTROLS)
    return torch.stack((*effects, *erased, *controls)), TRAIN.base.parent.invalid(args)
