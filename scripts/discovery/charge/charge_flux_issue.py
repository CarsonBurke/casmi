"""Expose endpoint occupation and intervention controls on signed physical measurements."""

from __future__ import annotations

import torch

from scripts.discovery import charge_flux_fit as TRAIN
from scripts.discovery import trajectory_shift_issue as scalar

PARENT = scalar.PARENT
ARMS = (*TRAIN.ARMS, *("flux_" + k for k in TRAIN.charge_reader.CONTROLS), "scalar")
PRIMARY = ("flux", "scalar")
EVENT_AXES = True
DEPENDENCIES = (scalar, *scalar.DEPENDENCIES, TRAIN.charge_flux, TRAIN.charge_reader, TRAIN.archive)


class EventTable(scalar.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        TRAIN.attach(self, role)


def corrections(nets, table, ids, cap):
    args = TRAIN.features(table, ids, table.batch(ids, cap))
    baseline = scalar.reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        responses = [nets[arm](*args) for arm in TRAIN.ARMS]
        responses.extend(nets["flux"](*args, mode=mode) for mode in TRAIN.charge_reader.CONTROLS)
        responses.append(baseline(*args[:-1]))
    return torch.stack(responses), TRAIN.invalid(args)
