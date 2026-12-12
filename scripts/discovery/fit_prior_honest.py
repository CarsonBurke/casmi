"""Verified donor-only search calibration for raw TRAIN menus."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from scripts.discovery import fit_prior as prior
from scripts.discovery import fit_prior_honest_fit as fit
from scripts.discovery import fit_projection, panel_ancestry, rel_ions
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@dataclass(frozen=True, slots=True, eq=False)
class Bank(prior.Bank):
    """The menu and paired Structure release are part of this calibration's identity."""

    menu: str
    oof: str
    projection: str


def load(pin, device="cuda"):
    """Load all four roots only after checking the new negative sampler and ancestry."""
    doc, folds, identities = fit.verify(pin)
    models = {}
    for k, stats in zip(fit.FOLDS, doc["fits"], strict=True):
        path = Path(stats["parent"]["artifact"])
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        models[k] = prior.unpack(state, stats, device)
        require(panel_ancestry._identity(path) == identities[k], "changed model during load")
    params = {
        (a, key): np.asarray([r["models"][a][key] for r in doc["fits"]], np.float32)
        for a in fit.policy.ARMS
        for key in ("coeff", "outside")
    }
    for x in params.values():
        x.flags.writeable = False
    observations = rel_ions.load_fit()
    require(data.sha(observations.owners) == fit_projection.OWNERS_SHA, "wrong observation order")
    cfg = doc["contract"]
    folds = np.frombuffer(folds.tobytes(), np.uint8)
    return Bank(
        pin,
        folds,
        observations.owners,
        MappingProxyType(models),
        MappingProxyType(params),
        observations.values,
        cfg["menu"],
        cfg["oof"],
        cfg["inputs"],
    )


def scalar_tables(bank, rows, ions=None, arm="joint", *, tensor=False):
    require(type(bank) is Bank, "expected donor-only search release")
    return prior.scalar_tables(bank, rows, ions, arm, tensor=tensor)
