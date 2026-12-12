"""Equal-scan quadrature of full physical peak trains, without any molecule metadata."""

from typing import NamedTuple

import numpy as np
import torch
from numba import njit

VIEWS = 8
POINTS = 128


@njit(cache=True)
def addresses(groups, offsets, mz, intensity, precursor, charge, views=VIEWS, points=POINTS):
    """Interleaved systematic sampling. A complete view is one midpoint per stratum.

    The phase rotates across strata to avoid repeatedly missing the same
    acquisition when scan counts and the sampling grid are commensurable.
    Sublinear sampling keeps weak peaks represented. Each ion's original
    abundance and scan travel together through the encoder.
    """
    size = views * points
    out = np.full((len(groups) - 1, views, points, 2), -1, np.int32)
    weights = np.empty(
        np.max(np.diff(offsets[groups[0] : groups[-1] + 1])) if groups[-1] > groups[0] else 1, np.float64
    )
    for owner in range(len(groups) - 1):
        first, end = groups[owner], groups[owner + 1]
        for s in range(first, end):
            a, b = offsets[s], offsets[s + 1]
            total = 0.0
            for k in range(a, b):
                w = np.sqrt(np.sqrt(min(0.25, np.float64(intensity[k]))))
                if mz[k] > precursor[s] - 0.55 and abs(charge[s]) == 1:
                    w *= 0.15
                total += w
                weights[k - a] = total
            if not total > 0:
                raise ValueError("empty acquisition mass")
            # Draw all integer r for which (r+1/2)/size belongs to this scan.
            lo = int(np.ceil(size * (s - first) / (end - first) - 0.5))
            hi = int(np.ceil(size * (s - first + 1) / (end - first) - 0.5))
            k = a
            for r in range(lo, hi):
                target = total * ((r + 0.5) * (end - first) / size - (s - first))
                while k + 1 < b and weights[k - a] <= target:
                    k += 1
                j = r // views
                v = (r + j * 3) % views
                out[owner, v, j, 0] = k
                out[owner, v, j, 1] = s
    return out


class Peaks(NamedTuple):
    mz: torch.Tensor
    loss: torch.Tensor
    adduct: torch.Tensor
    context: torch.Tensor


def select(x, positions):
    """One physical ion, its complementary loss, intensity and acquisition state."""
    peak, scan = positions.long().unbind(-1)
    # No positions are requested for unsupported owners at scoring time.
    mz = x.mz[peak]
    precursor = x.pmz[scan]
    charge = x.charge[scan].float()
    loss = (precursor - mz) * charge.abs()
    abundance = x.intensity[peak]
    ce = x.ce[scan]
    positive = ce > 0
    observed = torch.where(positive, ce, 0.0)
    count = positive.sum(-1)
    mean = observed.sum(-1) / count.clamp_min(1)
    hi = observed.amax(-1)
    lo = torch.where(positive, ce, hi[..., None]).amin(-1)
    context = torch.stack(
        (
            abundance.sqrt(),
            abundance.clamp_min(1e-10).log() / 10,
            mz / 500,
            loss / 500,
            precursor / 500,
            charge / 2,
            mz / precursor.clamp_min(1.0),
            mean / 50,
            (hi - lo) / 50,
            (count == 0).float(),
            (loss.abs() < 0.55).float(),
            mz - mz.round(),
            loss - loss.round(),
            precursor - precursor.round(),
            (loss < 0).float(),
            (count > 1).float(),
        ),
        -1,
    )
    return Peaks(mz, loss, x.adduct[scan], context)


class Quadrature:
    """Only peak and acquisition addresses are resampled between passes."""

    def __init__(self, x, device):
        self.x = x.device(device)
        self.table = torch.empty(len(x), VIEWS, POINTS, 2, dtype=torch.int32, device=device)
        for start in range(0, len(x), 4096):
            groups = x.owner_offsets[start : start + 4097]
            block = addresses(groups, x.peak_off, x.mz, x.intensity, x.pmz, x.charge)
            if not np.array_equal(block[:, 0, 0, 0] >= 0, np.diff(groups) > 0):
                raise ValueError("wrong quadrature eligibility")
            self.table[start : start + len(block)].copy_(torch.from_numpy(block))

    def get(self, ids, view):
        return select(self.x, self.table[ids, view])
