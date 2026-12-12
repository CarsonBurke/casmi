"""Learn correlated emissions with the same marginal chemistry as scalar."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import concerted_fragmentation as model
from casmi.inverse import concerted_marginal, withheld_ion
from scripts.discovery import conditional_innovation_fit as base
from scripts.discovery import event_fit
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_concerted_fragmentation_20261212")
MODULE = "scripts.discovery.concerted_fragmentation_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS, METRICS = base.BATCH, base.EPOCHS, base.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
measure = base.measure


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    ancestor = base.contract()
    cfg = event_fit.contract(TRIAL, ancestor["upstream"], model, concerted_marginal, withheld_ion, base)
    return dict(cfg, score=ancestor, states=concerted_marginal.STATES)


def verify():
    """Independent FP64 gradients on a real peak geometry with extreme rate ratios."""
    shape = (8, 11, 96, concerted_marginal.STATES)
    g = torch.Generator().manual_seed(37883)
    mass = torch.randn(shape, generator=g).mul_(2.7).exp_()
    area = torch.rand((*shape[:2], shape[-1]), generator=g) * 3
    weight = torch.rand((shape[0], shape[2]), generator=g) * 2
    slope = torch.randn(shape[:2], generator=g)
    mass[0] = area[0] = 0
    weight[1, 1:] = 0
    weight[2] = 2

    def run(device, dtype):
        x = [t.to(device=device, dtype=dtype).requires_grad_() for t in (mass, area, weight)]
        value = concerted_marginal.evidence(*x)
        return [value, *torch.autograd.grad(value, x, slope.to(value))]

    errors = []
    for a, b in zip(run("cuda", torch.float32), run("cpu", torch.float64), strict=True):
        diff = (a.detach().cpu().double() - b).abs()
        errors.append([(diff / (1 + b.abs())).max().item(), diff.max().item()])
    require(max(x for x, _ in errors) < 7e-5, f"joint emission adjoint mismatch {errors}")
    return errors


def training_table(stats):
    stats["joint_value_and_grad"] = verify()
    return base.training_table(stats)


if __name__ == "__main__":
    base.main(TRIAL)
