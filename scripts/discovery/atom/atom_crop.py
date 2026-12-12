"""Acquisition-level corruption with intact peak/scan relationships."""

import torch

from casmi.inverse import atom_quadrature as q
from scripts.discovery import atom_race
from scripts.discovery.refit_model_data import require

NAME = "crop"
MODULES = ()
model = atom_race.base.model.AtomIon


def addresses(counts, start, width, view, strata):
    # Invert the interleaved assignment in atom_quadrature.addresses.
    size = q.VIEWS * q.POINTS
    offset = (view[:, None] - 3 * strata) % q.VIEWS
    r = strata * q.VIEWS + offset
    source = ((2 * r + 1) * width[:, None] + 2 * size * start[:, None]) // (2 * counts[:, None])
    source = source % size
    point = source // q.VIEWS
    return (source + 3 * point) % q.VIEWS, point


def conceal(context, hidden):
    context[..., 7:9].masked_fill_(hidden[:, None, None], 0)
    context[..., 9].masked_fill_(hidden[:, None], 1)
    context[..., 15].masked_fill_(hidden[:, None], 0)


class Crop:
    def __init__(self, original):
        self.original = original
        self.counts = original.x.owner_offsets.diff().long()
        self.grid = torch.arange(q.POINTS, device=self.counts.device)

    def get(self, ids, view):
        if isinstance(view, int):
            return self.original.get(ids, view)
        sizes = self.counts[ids]
        choose, begin, hide = torch.rand(3, len(ids), device=ids.device)
        span = torch.where(choose < 0.5, sizes, torch.minimum(sizes, 1 + (choose >= 0.75).long()))
        start = torch.where(span == sizes, 0, (begin * sizes).long())
        a, b = addresses(sizes, start, span, view, self.grid)
        peaks = q.select(self.original.x, self.original.table[ids[:, None], a, b])
        conceal(peaks.context, hide < 0.35)
        return peaks


def make(pin):
    require(pin is None, "no initialization")
    fit = atom_race.Race(correct=True)
    fit.measurements = Crop(fit.measurements)
    return fit
