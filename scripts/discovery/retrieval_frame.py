"""Regularize actual normalized inverse directions without changing any served tensor."""

import sys
from pathlib import Path

import torch

from casmi.inverse import pair_objective
from scripts.discovery import catalogue_fit
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery.refit_model_data import require

ARMS = ("spread", "agree", "both")
ROOT = Path("data/tmp/discovery_retrieval_frame_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.retrieval_frame"


def contract():
    parent = amplitude.contract()
    code = dict(parent["code"])
    code[amplitude.__name__] = parent["trainer"]
    code[pair_objective.__name__] = data.digest(pair_objective.__file__)
    return dict(parent, code=code, arms=list(ARMS), trainer=data.digest(DRIVER))


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def upload(original, device):
    return amplitude.upload(original, device)


def make(arm):
    require(arm in ARMS, "wrong frame treatment")
    return amplitude.make("duplex")


class Measured:
    """Expose the same stochastic realization used by the existing paired loss."""

    def __init__(self, net):
        self.net = net
        self.negative_scores = net.negative_scores

    def spectrum(self, *args, **kwargs):
        query, logits = self.net.spectrum(*args, **kwargs)
        self.query = query[:, self.net.log_odds.out_features :] / 24
        return query, logits

    def candidate(self, bits):
        candidate = self.net.candidate(bits)
        self.keys = candidate[:, self.net.log_odds.out_features :]
        return candidate


def gram(x, live, n):
    centered = (x - (x * live[:, None]).sum(0) / n) * live[:, None]
    power = centered.square().sum() / n
    return (centered @ centered.T).float() / power.clamp_min(1e-6)


def penalties(query, keys, groups, live):
    n = live.sum().clamp_min(1)
    a = gram(query, live, n)
    b = gram(keys, live, n)
    eligible = (groups[:, None] != groups[None, :]) & live[:, None] & live[None, :]
    scale = n / eligible.sum().clamp_min(1)
    spread = ((a.square() + b.square()) * eligible).sum() * (16 * scale)
    agree = ((a - b).square() * eligible).sum() * (32 * scale)
    return spread, agree


class Update(amplitude.Update):
    def __init__(self, arm, table, extra):
        super().__init__("duplex", table, extra)
        self.treatment = arm
        self.totals = torch.zeros(7, device="cuda")

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table, owners, ids = self.table, self.table.owners, self.ids
        groups = owners.groups[ids]
        measured = Measured(self.net)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = pair_objective.objective(
                measured,
                *owners.observations(ids),
                owners.fingerprints(ids),
                groups,
                self.live,
                *table.gather(self.addr[:width]),
                kernel=base.KERNEL,
            )
            spread, agree = penalties(measured.query, measured.keys, groups, self.live)
            loss = losses[0]
            if self.treatment != "agree":
                loss = loss + spread
            if self.treatment != "spread":
                loss = loss + agree
        (loss / self.denom).backward()
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5:].add_(torch.stack((spread.detach(), agree.detach())))


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
