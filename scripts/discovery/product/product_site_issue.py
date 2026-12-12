"""Issue the two new fits and controls. Restore signed ancestors at pricing."""

from __future__ import annotations

import torch

from scripts.discovery import charge_flux_issue as charge
from scripts.discovery import product_site_fit as TRAIN

ARMS = (*TRAIN.ARMS, *("routed_" + mode for mode in TRAIN.model.CONTROLS))
PRIMARY = ("routed", "marginal")
EVENT_AXES = True
EventTable = charge.EventTable
DEPENDENCIES = (charge, *charge.DEPENDENCIES, TRAIN.model, TRAIN.charge)


def corrections(nets, table, ids, cap):
    args = TRAIN.charge.features(table, ids, table.batch(ids, cap))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        responses = [nets[arm](*args) for arm in TRAIN.ARMS]
        responses.extend(nets["routed"](*args, mode=mode) for mode in TRAIN.model.CONTROLS)
    return torch.stack(responses), TRAIN.charge.invalid(args)
