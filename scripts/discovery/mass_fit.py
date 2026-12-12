"""Factor fragment mass resolution against direct local supervision in a single network."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from casmi.inverse import capacity, isomer, pair_objective, refit
from scripts.discovery import adaptive_fit, catalogue_fit, mass_grid, mass_spectra, rotation_fit, round_fit
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("mass", "anchor", "joint")
PROJECTIONS = {"mass": "mass", "anchor": "original", "joint": "mass"}
MORGAN = isomer.CHANNELS[0]
ANCHOR_WEIGHT = 64 * (1 - MORGAN / refit.BITS)
ROOT = Path("data/tmp/discovery_mass_fit_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.mass_fit"


def contract():
    parent = rotation_fit.contract()
    code = dict(parent["code"])
    for module in (
        rotation_fit,
        capacity,
        capacity.tower,
        adaptive_fit,
        catalogue_fit,
        mass_grid,
        mass_spectra,
    ):
        code[module.__name__] = data.digest(module.__file__)
    releases = (mass_spectra.FIT, mass_spectra.RECEIVER, mass_grid.PIN)
    require(all(len(pin) == 64 for pin in releases) and len(set(releases)) == 3, "unreleased projections")
    return dict(
        parent,
        code=code,
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        architecture="structure",
        projections=PROJECTIONS,
        anchor_weight=ANCHOR_WEIGHT,
        mass_fit=mass_spectra.FIT,
        mass_receiver=mass_spectra.RECEIVER,
        grid=mass_grid.PIN,
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unknown objective")
    return adaptive_fit.make("structure")


def upload(original, device):
    x = mass_spectra.load_fit()
    require(
        x.sha256 == mass_spectra.FIT
        and x.width == original.width == refit.WIDTH
        and all(
            np.array_equal(getattr(original, k), getattr(x, k)) for k in ("owners", "owner_offsets", "scan")
        ),
        "changed training observations",
    )
    return round_fit.upload([x], original.owners, int(np.diff(x.indptr).max()), device)


def objective(
    model,
    indices,
    weights,
    bits,
    composition,
    live,
    negative,
    negative_group,
    log_weight,
    *,
    anchor,
    kernel="dense",
):
    """Restore Morgan-2 supervision without an extra prediction or a second pass over logits."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    terms = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none")
    bce = (terms.mean(1) * live).sum()
    local = (terms[:, :MORGAN].mean(1) * live).sum()
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    expanded = isomer._expanded(scores, other, composition, live, negative_group, log_weight)
    paired = pair_objective.paired_loss(scores, composition, live)
    loss = 64 * bce + retrieval.sum() + expanded.sum() + paired.sum()
    if anchor:
        loss = loss + ANCHOR_WEIGHT * local
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), expanded.sum(), local))


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        super().__init__("structure", table, None)
        self.obs = extra if PROJECTIONS[arm] == "mass" else None
        self.anchor = arm in ("anchor", "joint")
        self.totals = torch.zeros(6, device="cuda")

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        ids = self.ids
        owners = self.table.owners
        with torch.autocast("cuda", dtype=torch.bfloat16):
            observations = (
                owners.observations(ids) if self.obs is None else (self.obs[0][ids].long(), self.obs[1][ids])
            )
            losses = objective(
                self.net,
                *observations,
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                *self.table.gather(self.addr[:width]),
                anchor=self.anchor,
                kernel=base.KERNEL,
            )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
