"""Issue two directed shift fits, fixed readout interventions and a scalar control."""

from __future__ import annotations

from functools import lru_cache

import torch

from scripts.discovery import conditional_innovation_issue as previous
from scripts.discovery import event_fit
from scripts.discovery import trajectory_shift_fit as TRAIN

PARENT = "cb9f84e3708cc219166b1ba6387a7250511814202dea540fab22794f2322687a"
ARMS = (*TRAIN.ARMS, "six_erase", "twelve_erase", "twelve_near", "twelve_reverse", "scalar")
PRIMARY = ("twelve", "scalar")
EVENT_AXES = True
EventTable = previous.EventTable
DEPENDENCIES = (previous, *previous.DEPENDENCIES, TRAIN.model)


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(previous.TRAIN, PARENT)["scalar"]


def corrections(nets, table, ids, cap):
    physical = table.batch(ids, cap)
    args = TRAIN.parent.parent.features(table, ids, physical)
    graph = args[-1]
    baseline = reference()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # All six interventions share the same graph. The short input is the
        # exact prefix verified in the fit, with the same compact row stride.
        delayed = TRAIN.model.transport(graph, 12)
        effects = {"scalar": baseline(*args)}
        for name in TRAIN.ARMS:
            net = nets[name]
            h = net.graph(graph)
            signal = delayed[:, : net.hops * TRAIN.model.CHANNELS].contiguous()
            for arm in ARMS:
                prefix, _, suffix = arm.partition("_")
                if prefix == name:
                    state = net.state(graph, control=suffix or "aligned", values=signal, hidden=h)
                    effects[arm] = net(*args[:-1], state)
        return torch.stack([effects[arm] for arm in ARMS]), TRAIN.parent.parent.invalid(args)
