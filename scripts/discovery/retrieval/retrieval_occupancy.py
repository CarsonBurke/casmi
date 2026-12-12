"""Separate positive and absent evidence using FIT-only conditional occurrence priors."""

import sys
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.inverse import capacity
from scripts.discovery import adaptive_fit, catalogue_fit, refit_spectra_features
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery.refit_model_data import require

ARMS = ("event", "absence", "center")
ROOT = Path("data/tmp/discovery_retrieval_occupancy_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.retrieval_occupancy"
FIRST = int(refit_spectra_features.BASE[-2])
ADDUCTS = 24
BANDS = 4
CELLS = (ADDUCTS + 1) * BANDS
SMOOTH = 128


def contract():
    parent = amplitude.contract()
    code = dict(parent["code"])
    code[amplitude.__name__] = parent["trainer"]
    code[refit_spectra_features.__name__] = data.digest(refit_spectra_features.__file__)
    return dict(parent, code=code, arms=list(ARMS), trainer=data.digest(DRIVER), smooth=SMOOTH)


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


@njit(cache=True)
def accumulate(ptr, indices, values, width):
    """One binary and one compressed-amplitude accumulation per distinct retained token."""
    sums = np.zeros((2, CELLS, width), np.float32)
    rows = np.zeros(CELLS, np.int64)
    for owner in range(len(ptr) - 1):
        a, b = ptr[owner], ptr[owner + 1]
        adduct = ADDUCTS
        power = total = 0.0
        for i in range(a, b):
            k = indices[i]
            if FIRST <= k < FIRST + ADDUCTS:
                adduct = min(adduct, k - FIRST)
            w = values[i]
            total += w
            power += w * w
        cell = adduct * BANDS + (b - a - 1) // 160
        rows[cell] += 1
        factor = power / total
        for i in range(a, b):
            k = indices[i]
            sums[0, cell, k] += 1
            sums[1, cell, k] += np.sqrt(values[i] * factor)
    return sums, rows


def background(ptr, indices, values, width):
    require(
        len(ptr) > 1
        and ptr[0] == 0
        and ptr[-1] == len(indices) == len(values)
        and np.all((np.diff(ptr) > 0) & (np.diff(ptr) <= 640))
        and indices.min() >= 0
        and indices.max() < width
        and values.min() > 0,
        "invalid FIT coordinates",
    )
    sums, rows = accumulate(ptr, indices, values, width)
    sums += sums.sum(axis=1, keepdims=True) * (SMOOTH / rows.sum())
    sums /= rows[None, :, None] + SMOOTH
    require(np.isfinite(sums).all() and sums[0].max() <= 1.000001, "bad conditional means")
    return sums, rows


def upload(original, device):
    require(original.width == base.refit.WIDTH and len(original.owners) == 70902, "unexpected FIT")
    x, n = background(original.indptr, original.indices, original.values, original.width)
    print("FIT cell count", n.tolist(), flush=True)
    return torch.as_tensor(x, dtype=torch.bfloat16, device=device)


def regime(indices, count):
    adduct = indices - FIRST
    lead = adduct.masked_fill((adduct < 0) | (adduct >= ADDUCTS), ADDUCTS).amin(dim=1)
    return lead * BANDS + (count - 1) // 160


class Occupancy(amplitude.Duplex):
    def __init__(self, treatment, **kwargs):
        super().__init__(**kwargs)
        self.treatment = treatment
        if treatment != "event":
            self.register_buffer("mean", torch.zeros((CELLS, self.mass.shape[0]), dtype=torch.bfloat16))

    def project(self, indices, weights, *, kernel="dense"):
        require(kernel == "dense", "dense residual projection required")
        width = self.mass.shape[0]
        rows = weights.new_zeros((2, len(weights), width + 16))
        rows[0].scatter_(1, indices, weights)
        count = (indices != width).sum(dim=1)
        if self.treatment == "center":
            second = amplitude.compress(weights)
        else:
            second = (weights > 0).to(weights.dtype)
            if self.training:
                second.div_(0.88)
        rows[1].scatter_(1, indices, second)
        residual = rows[1, :, :width]
        if self.treatment != "event":
            residual.sub_(self.mean.index_select(0, regime(indices, count)))
        if self.treatment != "center":
            residual.mul_(count.float().rsqrt()[:, None].to(weights.dtype))
        maps = self.mass.unflatten(1, (2, -1)).transpose(0, 1)
        signals = torch.bmm(rows[:, :, :width], maps)
        return signals.transpose(0, 1).flatten(1)


def make(arm):
    require(arm in ARMS, "wrong occupancy treatment")
    return capacity._expand(Occupancy(arm, spectral=capacity.SPECTRAL), capacity.STRUCTURE)


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        # Preserve the original random stream, replacing only the constructor.
        torch.manual_seed(37883)
        self.net = make(arm).cuda()
        if arm != "event":
            self.net.mean.copy_(extra[int(arm == "center")])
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
