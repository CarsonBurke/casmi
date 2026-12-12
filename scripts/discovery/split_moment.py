"""Match the chemistry shared by complementary acquisitions to the structure kernel."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from casmi.inverse import pair_objective
from scripts.discovery import catalogue_fit, round_fit, view_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery import retrieval_frame as frame
from scripts.discovery.refit_model_data import require

ARMS = ("single", "paired", "cross")
ROOT = Path("data/tmp/discovery_split_moment_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.split_moment"


def contract():
    parent = frame.contract()
    code = dict(parent["code"])
    for module in (frame, view_spectra, round_fit):
        code[module.__name__] = data.digest(module.__file__)
    return dict(parent, code=code, arms=list(ARMS), trainer=data.digest(DRIVER), views=view_spectra.FIT)


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unknown replicate objective")
    return amplitude.make("duplex")


def upload(original, device):
    views = view_spectra.load_fit()
    require(len(views) == 2 and len(original.owners) == 70902, "changed scan support")
    return round_fit.upload(views, original.owners, int(np.diff(original.indptr).max()), device)


def sample(ids, n, draw, coin):
    """Draw exactly B/2 rows without replacement, then pick the exposed half."""
    positions = draw.argsort()[: len(ids) // 2]
    owner = ids[positions]
    return positions, owner + n * coin.long(), owner + n * (~coin).long()


def discrepancy(q, other, keys, groups, live, arm):
    n = live.sum().clamp_min(1)
    target = frame.gram(keys, live, n)
    first = frame.gram(q, live, n) - target
    if arm == "single":
        loss = first.square()
    else:
        second = frame.gram(other, live, n) - target
        if arm == "paired":
            loss = 0.5 * (first.square() + second.square())
        else:
            require(arm == "cross", "unexpected objective")
            loss = 0.25 * (first + second).square()
    eligible = (groups[:, None] != groups[None, :]) & live[:, None] & live[None, :]
    return (loss * eligible).sum() * (32 * n / eligible.sum().clamp_min(1))


class Update(amplitude.Update):
    def __init__(self, arm, table, extra):
        super().__init__("duplex", table, extra)
        self.treatment = arm
        self.views = extra
        self.totals = torch.zeros(6, device="cuda")
        require(table.owners.indices.shape[1] == extra[0].shape[1], "unexpected observation width")

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table, ids = self.table, self.ids
        owners = table.owners
        groups = owners.groups[ids]
        pos, chosen, alt = sample(
            ids,
            len(owners.indices),
            torch.rand(len(ids), device=ids.device),
            torch.rand(len(ids) // 2, device=ids.device) < 0.5,
        )
        cols, amp = self.views
        index, weights = owners.observations(ids)
        index.index_copy_(0, pos, cols[chosen].long())
        weights.index_copy_(0, pos, amp[chosen])
        measured = frame.Measured(self.net)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = pair_objective.objective(
                measured,
                index,
                weights,
                owners.fingerprints(ids),
                groups,
                self.live,
                *table.gather(self.addr[:width]),
                kernel=base.KERNEL,
            )
            other = None
            if self.treatment != "single":
                signal = self.net.project(
                    cols[alt].long(), F.dropout(amp[alt], 0.12, True), kernel=base.KERNEL
                )
                half = F.normalize(self.net.query(self.net.encoder(signal)).float())
                other = measured.query.index_copy(0, pos, half)
            penalty = discrepancy(measured.query, other, measured.keys, groups, self.live, self.treatment)
        ((losses[0] + penalty) / self.denom).backward()
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(penalty.detach())


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
