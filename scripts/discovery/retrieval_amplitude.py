"""Allocate an expanded spectral map to native and compressed acquisition amplitudes."""

import sys
from pathlib import Path

import torch

from casmi.inverse import capacity, tower
from scripts.discovery import adaptive_fit, catalogue_fit, rotation_fit
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("broad", "duplex")
ROOT = Path("data/tmp/discovery_retrieval_amplitude_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.retrieval_amplitude"


def contract():
    parent = rotation_fit.contract()
    code = dict(parent["code"])
    for module in (rotation_fit, capacity, tower, adaptive_fit, catalogue_fit):
        code[module.__name__] = data.digest(module.__file__)
    return dict(
        parent,
        code=code,
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        spectral=capacity.SPECTRAL,
        structure=capacity.STRUCTURE,
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def compress(weights):
    """A zero (including erased or padded entries) remains exactly zero."""
    values = weights.float()
    power = values.square().sum(dim=1, keepdim=True)
    total = values.sum(dim=1, keepdim=True)
    scale = power / total.masked_fill(total == 0, 1)
    return (values * scale).sqrt().to(weights.dtype)


class Duplex(tower.Tower):
    def project(self, indices, weights, *, kernel="dense"):
        require(kernel == "dense", "duplex requires dense projection")
        width = self.mass.shape[0]
        rows = weights.new_zeros((2, len(weights), width + 16))
        rows[0].scatter_(1, indices, weights)
        rows[1].scatter_(1, indices, compress(weights))
        maps = self.mass.unflatten(1, (2, -1)).transpose(0, 1)
        signals = torch.bmm(rows[:, :, :width], maps)
        return signals.transpose(0, 1).flatten(1)


def make(arm):
    require(arm in ARMS, "unknown amplitude model")
    cls = Duplex if arm == "duplex" else tower.Tower
    return capacity._expand(cls(spectral=capacity.SPECTRAL), capacity.STRUCTURE)


def upload(original, device):
    require(original.width == base.refit.WIDTH, "changed observations")
    return None


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        # Preserve the original random stream, replacing only the constructor.
        torch.manual_seed(37883)
        self.net = make(arm).cuda()
        self.net.prior.copy_(table.prior)
        self.replay = self.obs = None
        self.table = table
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.rate, weight_decay=0.025, fused=True, capturable=True
        )
        self.ids = torch.empty_like(table.rows[0, 0])
        self.live = torch.empty_like(table.live[0])
        self.addr = torch.empty_like(table.neg[0, 0])
        self.denom = len(table.owners.packed) / len(table.live)
        self.totals = torch.zeros(5, device="cuda")


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
