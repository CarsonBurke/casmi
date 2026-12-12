"""Issue base, aligned and within-scan reversed terms without labels."""

from __future__ import annotations

from functools import lru_cache

import torch

from scripts.discovery import event_fit
from scripts.discovery import trajectory_contrast_fit as TRAIN
from scripts.discovery import trajectory_shift_issue as previous

PARENT = "34fc8a507c9317dee578e6bdc68bd8ea3cd675afca74a7ece51321e906e833fd"
ARMS = tuple(f"{arm}_{suffix}" for arm in TRAIN.ARMS for suffix in ("base", "ratio", "reverse")) + (
    "six",
    "scalar",
)
PRIMARY = ("direct_ratio", "six")
EVENT_AXES = True
EventTable = previous.EventTable
DEPENDENCIES = (previous, *previous.DEPENDENCIES, TRAIN.model, TRAIN.classes)


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(previous.TRAIN, PARENT)["six"], previous.reference()


def corrections(nets, table, ids, cap):
    core = TRAIN.parent.parent
    args = core.features(table, ids, table.batch(ids, cap))
    six, scalar = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = [nets[arm](*args, reverse=True) for arm in TRAIN.ARMS]
        z.append(torch.stack((six(*args), scalar(*args))))
    return torch.cat(z), core.invalid(args)
