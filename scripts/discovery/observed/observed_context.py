"""Candidate-local physical events and donor conservation on original menu positions."""

import sys

import numpy as np
import torch

from scripts.discovery import cleavage_fit, context_issue, observed_cleavage, rel_reader_data
from scripts.discovery import context_fit as TRAIN
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ARMS = (*TRAIN.ARMS, "erased_root")
OUTPUT = (*ARMS, "erased_donor")
DEPENDENCIES = (context_issue,)


class Table:
    """The endpoint dictionary and physical cuts refer to the same source drawing."""

    def __init__(self, virtual):
        table = observed_cleavage.adapter(virtual)
        self.store = table.store
        self.peaks = table.peaks
        self.cost = table.store.cost
        self.colors = TRAIN.topology(virtual.sites)

    batch = cleavage_fit.Table.batch

    def context(self, ids, cap):
        batch = self.batch(ids, cap)
        return batch, TRAIN.model.endpoints(batch[0], self.store.index[ids], self.colors)


def corrections(nets, table, ids, cap):
    batch, codes = table.context(ids, cap)
    packed, sides, *rest = batch

    def physical(name, *, retain=True):
        net = nets[name]
        x = net.neighborhood(sides, codes) if retain and net.neighborhood is not None else sides
        return net.physical(packed, x, *rest)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = [physical(k) for k in TRAIN.ARMS]
        effects.append(physical("context", retain=False))
    return torch.stack(effects), packed.overflow


@torch.no_grad()
def add(nets, physical, support):
    """No centered offsets or formula normalization. Inputs share the restored owner axis."""
    require(
        physical.shape == (len(ARMS), *support.shape[:2])
        and support.ndim == 3
        and support.shape[-1] == TRAIN.model.CHANNELS
        and support.dtype == physical.dtype == torch.float32,
        "wrong context axes",
    )
    donor = nets["donor"].conservation(support)
    integrated = nets["context"].conservation(support)
    conditional = nets["conditional"].conservation(support)
    root, without_root, context, auxiliary, erased = physical.unbind()
    return torch.stack(
        (
            root,
            without_root + donor,
            context + integrated,
            auxiliary + conditional,
            erased + integrated,
            context,
        )
    )


@torch.no_grad()
def parity(nets, table, virtual, physical):
    """Independently replay the unmodified trained model on the full historical bridge."""
    from scripts.discovery import analog_memory_raw, event_issue

    channels = analog_memory_raw.load("history")
    raw = virtual.source
    require(
        channels.menu == raw.menu and np.array_equal(channels.owners, raw.owners),
        "different donor owner alignment",
    )
    support = rel_reader_data.upload(channels.values)
    TRAIN.check(support, raw.index.shape)
    projected = np.zeros((*virtual.index.shape, support.size(-1)), np.float32)
    keep = virtual.position >= 0
    projected[keep] = channels.values.reshape(-1, support.size(-1))[virtual.position[keep]]

    class Original:
        def __init__(self):
            self.store = table.store
            self.cost = table.cost
            self.support = rel_reader_data.upload(projected)
            self.colors = table.colors
            self.peaks = table.peaks

        batch = cleavage_fit.Table.batch
        context = TRAIN.Table.context

    reference = event_issue.increments(context_issue, nets, Original())
    direct = virtual.restore(reference[: len(OUTPUT)])
    actual = add(nets, physical, support)
    error = float((direct - actual).abs().max().item())
    print("parity", direct.shape, error, flush=True)
    require(torch.equal(actual, direct), "context implementation changed")
    return dict(error=error, n=direct.numel(), donor=channels.sha256)
