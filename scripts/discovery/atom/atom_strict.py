"""Exact cyclic scan subsampling for a finite systematic peak table."""

import torch

from scripts.discovery import atom_crop, atom_race
from scripts.discovery.refit_model_data import require

NAME = "strict"
MODULES = (atom_crop,)
model = atom_crop.model
q = atom_crop.q


def addresses(counts, start, width, view, strata):
    size = q.VIEWS * q.POINTS
    offset = (view[:, None] - 3 * strata) % q.VIEWS
    r = strata * q.VIEWS + offset
    n = counts[:, None]
    source = ((2 * r + 1) * width[:, None] + 2 * size * start[:, None]) // (2 * n)
    left = 2 * size * start + counts - 1
    lo = left // (2 * counts)
    hi = (left + 2 * size * width) // (2 * counts) - 1
    source = source.clamp(lo[:, None], hi[:, None]) % size
    point = source // q.VIEWS
    return (source + 3 * point) % q.VIEWS, point


class Crop(atom_crop.Crop):
    def __init__(self, original):
        super().__init__(original)
        require(bool((self.counts <= q.VIEWS * q.POINTS).all()), "unrepresented scan")

    def get(self, ids, view):
        if isinstance(view, int):
            return self.original.get(ids, view)
        sizes = self.counts[ids]
        choose, begin, hide = torch.rand(3, len(ids), device=ids.device)
        span = torch.where(choose < 0.5, sizes, torch.minimum(sizes, 1 + (choose >= 0.75).long()))
        start = torch.where(span == sizes, 0, (begin * sizes).long())
        a, b = addresses(sizes, start, span, view, self.grid)
        peaks = q.select(self.original.x, self.original.table[ids[:, None], a, b])
        atom_crop.conceal(peaks.context, hide < 0.35)
        return peaks


def make(pin):
    require(pin is None, "no initialization")
    fit = atom_race.Race(correct=True)
    fit.measurements = Crop(fit.measurements)
    return fit
