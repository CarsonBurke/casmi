"""Joint logit component on the authenticated physical FIT + deployment axis.

Use exactly once before training: table.native = weighted(table, slopes()).
The caller supplies conditional_innovation_fit.slopes from the four held-out
calibrators. B4 uses the single full FIT calibration bound to its energy release.
"""

from __future__ import annotations

import numpy as np
import torch

from scripts.discovery import cleavage_base, deployment_offsets, observed_early_table
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_hybrid as mixed
from scripts.discovery.refit_model_data import require

SLOPES = "197f3ba2df75d538dc5eff4f4482ec9f00b92b1411bfd4ebfc8d5fa51e896a36"
BASE = cleavage_base.FIT
DEPENDENCIES = (cleavage_base, deployment_offsets, observed_early_table, observed_early_table.prior)


def coefficient():
    require(
        BASE == observed_early_table.prior.FIT == deployment_offsets.cleavage_base.FIT,
        "different B4 calibration",
    )
    weight = observed_early_table.load_weights()[0]
    require(np.isfinite(weight), "invalid supplemental coefficient")
    return weight


def _weights(raw, fit_slopes, n, supplement):
    require(
        fit_slopes.shape == (n, 1)
        and fit_slopes.dtype == np.float32
        and np.isfinite(fit_slopes).all()
        and 0 < n < len(raw)
        and raw.ndim == 2
        and raw.dtype == torch.float32,
        "invalid physical slopes",
    )
    scale = np.full((len(raw), 1), supplement, np.float32)
    scale[:n] = fit_slopes
    return raw * torch.as_tensor(scale, device=raw.device)


def weighted(table, fit_slopes):
    proof = mixed.reference()["proof"]
    require(
        isinstance(table, mixed.Table)
        and table.proof == proof
        and table.native.shape == table.groups.shape == table.prior.shape == (proof["n"], 128)
        and table.n_fit == proof["selected"][0]
        and data.sha(fit_slopes) == SLOPES,
        "wrong mixed calibration or owner activation",
    )
    return _weights(table.native, fit_slopes, table.n_fit, coefficient())
