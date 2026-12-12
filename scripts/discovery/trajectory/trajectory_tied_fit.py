"""Paired training with cross-fitted transfer of within-composition fingerprint differences."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi.inverse import refit
from casmi.inverse import trajectory_tied as tied
from scripts.discovery import (
    adaptive_fit,
    catalogue_fit,
    fit_projection,
    rel_ions,
    rel_ions_encode,
    rotation_fit,
    trajectory_fit,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = tied.ARMS
ROOT = Path("data/tmp/discovery_trajectory_tied_20261212")
FOLD = Path("data/tmp/discovery_transfer_residual_20261212/fold.u8")
FOLD_PIN = "fbde688d14e669cdd2d4e39bb751aeeda971d6b133bc162d693d077aa1f4d8de"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.trajectory_tied_fit"


def folds():
    raw = FOLD.read_bytes()
    require(
        not FOLD.is_symlink() and len(raw) == 70902 and data.sha(raw) == FOLD_PIN,
        "unverified family split",
    )
    return np.frombuffer(raw, np.uint8)


def contract():
    parent = rotation_fit.contract()
    code = dict(trajectory_fit.contract()["code"])
    for module in (trajectory_fit, tied, rel_ions, rel_ions_encode):
        code[module.__name__] = data.digest(module.__file__)
    return dict(
        parent,
        code=code,
        trainer=data.digest(DRIVER),
        arms=list(ARMS),
        architecture="structure",
        transfer=dict(
            slots=tied.RANK,
            sources=list(tied.SOURCES),
            enabled={k: list(tied.active(k)) for k in ARMS},
            controls=FOLD_PIN,
            observations=rel_ions.FIT,
            receiver=rel_ions.RECEIVER,
        ),
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unregistered transfer recipe")
    return tied.extend_model(adaptive_fit.make("structure"))


def profile_direction(features, targets, groups):
    """Fit-only diagnostic on same-composition recipients within each individual fold."""
    order = torch.argsort(groups, stable=True)
    next_row = order.roll(-1)
    same = groups[order] == groups[next_row]
    a, b = order[same], next_row[same]
    delta = targets[a] - targets[b]
    u = features[a].float()
    v = features[b].float()
    margins = torch.stack(((u * delta[:, None]).sum(-1), -(v * delta[:, None]).sum(-1)))
    total = margins.sum(0)
    return torch.stack(
        (
            (total > 0).float().mean(0),
            (margins > 0).all(0).float().mean(0),
            (margins > 0).float().mean((0, 1)),
            features.float().norm(dim=2).mean(0),
        )
    )


class Transfer:
    def __init__(self, owners, device):
        self.device = device
        self.owners = owners
        self.basis = self.features = None

    @torch.no_grad()
    def prepare(self, table):
        start = perf_counter()
        owner = table.owners
        ions = rel_ions.load_fit()
        require(
            np.array_equal(ions.owners, self.owners)
            and data.sha(self.owners) == fit_projection.OWNERS_SHA
            and owner.packed.shape == (70902, refit.BITS // 8)
            and ions.sha256 == rel_ions.FIT,
            "invalid measurement rows",
        )
        source = tied.Source(owner.indices, owner.weights, torch.tensor(ions.values, device=self.device))
        del ions
        assignment = folds()
        rows = [torch.as_tensor(np.flatnonzero(assignment == f), device=self.device) for f in range(1, 5)]
        require(sum(map(len, rows)) == len(self.owners), "missing transfer role")
        sign = tied.sketch(refit.BITS, tied.RANK, self.device)
        targets = []
        for ix in rows:
            compressed = torch.cat([F.normalize(owner.fingerprints(part)) @ sign for part in ix.split(2048)])
            targets.append(tied.centered(compressed, owner.groups[ix]))
        ready = perf_counter()
        self.features, self.basis = source.fit(rows, targets, dtype=torch.bfloat16)
        diagnostic = torch.stack(
            [
                profile_direction(self.features[ix], y, owner.groups[ix])
                for ix, y in zip(rows, targets, strict=True)
            ]
        )
        require(
            torch.isfinite(diagnostic).all().item()
            and torch.isfinite(self.basis).all().item()
            and self.features.shape == (len(assignment), 2, tied.RANK),
            "nonfinite transfer statistic",
        )
        table.stats["transfer"] = dict(
            source=tied.SOURCES,
            prepare=ready - start,
            regression=perf_counter() - ready,
            folds=list(map(len, rows)),
            direction=diagnostic.tolist(),
        )
        print("Transfer measurements", table.stats["transfer"], flush=True)


def upload(original, device):
    return Transfer(original.owners, device)


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        if extra.features is None:
            extra.prepare(table)
        super().__init__("structure", table, None)
        tied.extend_model(self.net, extra.basis)
        self.obs = tied.extend_input(table.owners.indices, table.owners.weights, extra.features, arm)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.rate, weight_decay=0.025, fused=True, capturable=True
        )


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
