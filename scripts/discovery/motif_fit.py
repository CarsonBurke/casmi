"""Single-network training on local structural differences within FIT inventories."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import capacity, motif, pair_objective
from scripts.discovery import adaptive_fit, catalogue_fit, motif_bank, motif_inputs, rotation_fit
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = motif.ARMS
ROOT = motif_bank.ROOT
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.motif_fit"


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
        motif,
        motif_bank,
        motif_inputs,
    ):
        code[module.__name__] = data.digest(module.__file__)
    return dict(
        parent,
        code=code,
        trainer=data.digest(DRIVER),
        arms=list(ARMS),
        architecture="structure",
        projections=dict.fromkeys(ARMS, "original"),
        motifs=motif_inputs.PIN,
        bank=motif_bank.binding(),
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unknown conditional supervision")
    return adaptive_fit.make("structure")


def upload(original, device):
    inputs = motif_inputs.load(original.owners)
    return Extra(inputs, device)


class Extra:
    def __init__(self, inputs, device):
        self.counts = torch.tensor(inputs.counts, device=device)
        self.groups = torch.tensor(inputs.group, device=device)
        self.sizes = torch.tensor(inputs.sizes, device=device)
        self.digest = inputs.groups
        self.support = None

    def prepare(self, table):
        if self.support is None:
            require(data.sha(table.owners.groups.cpu().numpy()) == self.digest, "changed composition axis")
            self.support = motif.Support.create(self.counts, self.sizes, self.groups, table.prior)
            table.stats["motif"] = dict(prior=motif_inputs.PIN, parity=self.check(table))
            print("Prior check", table.stats["motif"], flush=True)
        return self.support

    def check(self, table):
        # Include extreme sizes and a padded observation. Exercise both compiled kernels.
        w = self.sizes[self.groups]
        ids = torch.cat((w.argmin()[None], w.argmax()[None], torch.arange(100, 148, device=w.device)))
        y = table.owners.fingerprints(ids)
        q = table.prior
        live = torch.arange(len(y), device=w.device) != len(y) - 1
        z = (
            q + (torch.arange(y.numel(), device=w.device).float().reshape_as(y) * 0.032).cos() * 4.0
        ).requires_grad_()
        # View as signed for devices without uint16 advanced indexing.
        k = self.counts.view(torch.int16)[self.groups[ids]].view(torch.uint16)
        stats = {}
        for arm in ARMS:
            value = self.support.loss(z, y, q, ids, live, arm)
            exact = motif.reference(z, y, q, k, w[ids], live, balanced=arm == "balanced")
            fast = torch.autograd.grad(value, z)[0]
            slow = torch.autograd.grad(exact, z)[0]
            diff = float((fast - slow).abs().max())
            require(
                torch.isclose(value, exact, rtol=5e-6, atol=1e-6).item()
                and diff < 2e-9
                and not fast[-1].any().item(),
                "changed per-bit objective or gradient",
            )
            stats[arm] = [float(value.detach()), float(exact.detach()), diff]
        return stats


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        super().__init__("structure", table, None)
        self.arm = arm
        self.support = extra.prepare(table)

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        owners = self.table.owners
        ids = self.ids
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = motif.objective(
                self.net,
                *owners.observations(ids),
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                *self.table.gather(self.addr[:width]),
                support=self.support,
                ids=ids,
                arm=self.arm,
                kernel=base.KERNEL,
            )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
