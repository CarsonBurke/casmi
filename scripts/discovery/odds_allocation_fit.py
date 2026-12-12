"""Compare posterior decision utilities on restored raw FIT physical competitions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import odds_allocation as odds
from scripts.discovery import cleavage_fit, event_fit
from scripts.discovery import conditional_innovation_fit as base
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_odds_allocation_20261212")
MODULE = "scripts.discovery.odds_allocation_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
CONFIG = {"rank": (2, 25), "sharp": (4, 25), "winner": (2, 1)}
ARMS = tuple(CONFIG)
BATCH, EPOCHS = base.BATCH, base.EPOCHS
METRICS = ("loss", "nll", "utility", "top1", "reached")
TRIAL = sys.modules[__name__]


def make(arm):
    require(arm in CONFIG, "unregistered ranking objective")
    return base.make("scalar")


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    ancestor = base.contract()
    cfg = event_fit.contract(TRIAL, ancestor["upstream"], odds, base)
    return dict(cfg, score=ancestor, decision={k: list(v) for k, v in CONFIG.items()})


def objective(z, target, active, arm):
    r, cutoff = CONFIG[arm]
    nll, best, kept = cleavage_fit.objective(z, target, active).unbind()
    utility = odds.award(z, target, r=r, cutoff=cutoff)
    score = torch.where(active, utility, 0).sum()
    scale = (8 if cutoff > 1 else 4) * odds.integral(r) / r
    loss = 0.3 * nll + 0.7 * scale * (kept - score)
    return torch.stack((loss, nll, score, best, kept))


def check(table):
    """Before capture check real FIT logit spans against a separate precision and solver."""
    source = table.prior[:BATCH]
    ref = source.cpu().double().requires_grad_()
    z = source.detach().requires_grad_()
    # Evaluate awards at different decision boundaries without using answer keys.
    rank = torch.arange(BATCH, device=z.device) % torch.isfinite(z).sum(1).clamp_max(25)
    y = z.detach().argsort(1, descending=True).gather(1, rank[:, None]).flatten()
    result = {}
    for arm, (r, cutoff) in CONFIG.items():
        a = odds.award(z, y, r=r, cutoff=cutoff)
        b = odds.award(ref, y.cpu(), r=r, cutoff=cutoff)
        (p,) = torch.autograd.grad(a.sum(), z)
        (q,) = torch.autograd.grad(b.sum(), ref)
        errors = [(a.cpu().double() - b).abs().max().item(), (p.cpu().double() - q).abs().max().item()]
        require(all(d < 3e-5 for d in errors), f"odds drift {arm}: {errors}")
        result[arm] = errors
    return result


def training_table(stats):
    table = base.training_table(stats)
    stats["max_value_gradient"] = check(table)
    return table


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = base.parent.features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    z = net.price(table.prior[ids], table.native[ids], rows.restore(delta), table.groups[ids])
    return objective(z, target, active, arm), base.parent.invalid(args)


if __name__ == "__main__":
    base.main(TRIAL)
