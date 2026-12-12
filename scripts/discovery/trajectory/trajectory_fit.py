"""Fixed-capacity optimizer and exposure factorial for the catalogue inverse."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi import optim
from casmi.inverse import capacity, pair_objective, trajectory
from scripts.discovery import adaptive_fit, catalogue_fit, rotation_fit
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("support", "polar", "joint")
PROJECTIONS = dict.fromkeys(ARMS, "original")
ROOT = Path("data/tmp/discovery_trajectory_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.trajectory_fit"


def contract():
    parent = rotation_fit.contract()
    code = dict(parent["code"])
    for module in (
        rotation_fit,
        capacity,
        capacity.tower,
        adaptive_fit,
        catalogue_fit,
        pair_objective,
        optim,
        trajectory,
    ):
        code[module.__name__] = data.digest(module.__file__)
    return dict(
        parent,
        code=code,
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        architecture="structure",
        projections=PROJECTIONS,
        confidence=["support", "joint"],
        matrix=["polar", "joint"],
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unregistered optimizer")
    return adaptive_fit.make("structure")


@torch.no_grad()
def parity(device):
    """Check both fused update kernels against the mathematical steps with nonzero history."""
    p = torch.arange(2 * 64 * 32, device=device, dtype=torch.float32).view(2, 64, 32)
    rate = torch.tensor(0.0025, device=device)
    banks = trajectory.Bank([torch.nn.Parameter(x) for x in p.sin().unbind()], 70)
    expected = banks.weight.clone()
    fast = torch.zeros_like(expected)
    slow = torch.zeros_like(expected)
    for k in (1, 2):
        g = (p * k).cos() * 0.01
        banks.grad.copy_(g)
        fast.lerp_(g, 0.15)
        slow.lerp_(g, 1 / 70)
        step = trajectory.polar((0.1 * g + 0.45 * (fast + slow)).bfloat16())
        expected.sub_(rate * (banks.scale * step.float() + 0.025 * expected))
        banks.step(rate, 0.025)
    delta = (banks.weight - expected).norm() / (expected - p.sin()).norm()
    require(
        delta.item() < 0.01 and torch.allclose(fast, banks.fast) and torch.allclose(slow, banks.slow),
        "fused optimizer drift",
    )
    return delta.item()


def upload(original, device):
    delta = parity(device)
    confidence = trajectory.reliability(original, data.BATCH)
    support = trajectory.Support.from_weights(confidence, device)
    require(len(support.cells) == 46211 and original.width == 65536, "changed FIT token support")
    print(
        "optimizer parity normalized error",
        delta,
        "observed cells",
        len(support.cells),
        "packed",
        support.width,
    )
    return support


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        super().__init__("structure", table, None)
        if arm in ("support", "joint"):
            extra.attach(self.net)
            self.obs = extra.observations(table.owners.indices, table.owners.weights)
        if arm in ("polar", "joint"):
            self.optimizer = trajectory.MatrixStep(self.net, self.rate, len(table.live))
        else:
            # The compressed mass parameter replaces the initial full-width leaf.
            self.optimizer = torch.optim.AdamW(
                self.net.parameters(), lr=self.rate, weight_decay=0.025, fused=True, capturable=True
            )


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
