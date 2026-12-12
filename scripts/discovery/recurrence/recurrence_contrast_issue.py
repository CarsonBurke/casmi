"""Issue the official development product support and two displaced controls."""

from __future__ import annotations

from functools import lru_cache

import torch

from scripts.discovery import event_fit, recurrence_batch
from scripts.discovery import recurrence_contrast_fit as TRAIN
from scripts.discovery import scan_marks_issue as parent

PARENT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
ARMS = (*TRAIN.ARMS, "quality", "cross", "erased", "plus", "minus")
PRIMARY = ("conditional", "quality")
COMPARISONS = (
    PRIMARY,
    ("conditional", "chemical"),
    ("conditional", "centered"),
    ("conditional", "direct"),
    ("chemical", "centered"),
    ("centered", "direct"),
    ("direct", "quality"),
    ("centered", "quality"),
    ("chemical", "quality"),
    ("conditional", "erased"),
    ("conditional", "plus"),
    ("conditional", "minus"),
    ("plus", "minus"),
    ("conditional", "cross"),
)
EVENT_AXES = True
DEPENDENCIES = (parent, *parent.DEPENDENCIES, recurrence_batch, *recurrence_batch.DEPENDENCIES)


class EventTable(parent.EventTable):
    def __init__(self, virtual, *, role, policy):
        if policy != "products":
            raise ValueError("unavailable recurrent observation support")
        super().__init__(virtual, role=role, policy=policy)
        recurrence_batch.attach(self, role, virtual=virtual, epochs=1, batch=TRAIN.BATCH)


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(parent.TRAIN, PARENT)["quality"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.features(table, ids, physical)
    quality, cross = reference(), parent.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        checks = nets["conditional"](*args, controls=True)
        effects = tuple(checks[0] if a == "conditional" else nets[a](*args) for a in TRAIN.ARMS)
        effects += (quality(*args[:6]), cross(*args[:5]))
    return torch.stack((*effects, *checks[1:])), TRAIN.invalid(args)
