"""Complementary-family forward fits for posterior extraction."""

import numpy as np
import torch

from scripts.discovery import atom_isotope as full
from scripts.discovery.refit_model_data import require, sha


def split(y):
    family = y.family.astype(np.uint64)
    hashed = family * np.uint64(0x9E3779B97F4A7C15)
    require(np.array_equal(y.held, hashed >> 60 == 0), "changed validation")
    return (hashed >> 59) & 1


class Fit(full.Fit):
    def __init__(self, fold):
        self.fold = fold
        super().__init__()

    def load(self):
        super().load()
        _, y = full.base.menus.fit()
        rows = np.flatnonzero(y.train & (split(y) == self.fold))
        self.rows = torch.as_tensor(rows, device="cuda")
        self.axis.update(training=len(rows), fold=self.fold, rows=sha(rows))


def fit(fold, pin):
    require(pin is None, "fresh")
    return Fit(fold)
