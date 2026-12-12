"""Augment an already role-projected spectrum, preserving all original columns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from casmi.inverse import refit
from scripts.discovery.refit_model_data import require

EXTRA = 4096
WIDTH = refit.WIDTH + EXTRA


@dataclass
class Augmented:
    indices: torch.Tensor
    weights: torch.Tensor

    def observations(self, ids):
        return self.indices[ids].long(), self.weights[ids]


def observations(table, moments, owners, *, flipped=False):
    """Keep the base row exactly, remapping the former padding index.

    A zero at the prior pad index would otherwise overwrite the first new
    coordinate in scatter-based encoders. The two rows share one final pad.
    """
    n = len(owners)
    ptr = moments.indptr
    lengths = np.diff(ptr)
    cols = moments.indices
    values = moments.values
    signs = moments.sign
    require(
        n > 0
        and np.array_equal(moments.owners, owners)
        and ptr.shape == (n + 1,)
        and table.indices.shape == table.weights.shape
        and table.indices.shape[0] == n
        and ptr[0] == 0
        and ptr[-1] == len(cols) == len(values)
        and (lengths >= 0).all()
        and (lengths <= EXTRA).all()
        and np.isfinite(values).all()
        and np.all((cols >= 0) & (cols < EXTRA))
        and signs.shape == (n,)
        and (np.abs(signs) == 1).all(),
        "misaligned moments",
    )
    if len(cols) > 1:
        skip = ptr[1:-1]
        boundaries = (skip > 0) & (skip < len(cols))
        monotone = cols[1:] > cols[:-1]
        monotone[skip[boundaries] - 1] = True
        require(monotone.all(), "repeated or unsorted moments")
    d = table.indices.device
    base = table.indices.shape[1]
    span = int(lengths.max())
    indices = table.indices.new_full((n, base + span), WIDTH)
    weights = table.weights.new_zeros(indices.shape)
    indices[:, :base] = table.indices.masked_fill(table.indices == refit.WIDTH, WIDTH)
    weights[:, :base] = table.weights
    if span:
        pos = torch.tensor(ptr, dtype=torch.int64, device=d)
        col = torch.tensor(cols, dtype=indices.dtype, device=d) + refit.WIDTH
        val = torch.tensor(values, dtype=weights.dtype, device=d)
        sign = torch.tensor(signs, dtype=weights.dtype, device=d) if flipped else None
        j = torch.arange(span, device=d)
        for a in range(0, n, 2048):
            b = min(a + 2048, n)
            gather = pos[a:b, None] + j
            pad = gather >= pos[a + 1 : b + 1, None]
            gather.masked_fill_(pad, 0)
            indices[a:b, base:] = col[gather].masked_fill_(pad, WIDTH)
            w = val[gather].masked_fill_(pad, 0.0)
            if sign is not None:
                w *= sign[a:b, None]
            weights[a:b, base:] = w
    return Augmented(indices, weights)
