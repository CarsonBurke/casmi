"""Acquire one tuple per observed ion without breaking scan or loss correspondence."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappush, heapreplace

import numpy as np
from numba import njit

from scripts.discovery import panel_spectra
from scripts.discovery.continuous_spectra import _require, _sha

PEAKS = 96
ADDUCTS = 22
FIELDS = (
    "mz",
    "loss",
    "pmz",
    "fraction",
    "intensity",
    "scan",
    "adduct",
    "polarity",
    "nce",
    "nscan",
    "ce0",
    "ce1",
    "ce2",
    "ce3",
    "ce4",
    "ce5",
)
FEATURES = len(FIELDS)


@dataclass(frozen=True, slots=True, eq=False)
class Ions:
    owners: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    sha256: str

    def __len__(self):
        return len(self.owners)


@lru_cache(maxsize=4)
def _adducts(vocab):
    """Express all inputs on the authenticated adduct axis, including smaller live vocabularies."""
    raw = (panel_spectra.CORPUS / "adducts.txt").read_bytes()
    _require(_sha(raw) == panel_spectra.ADDUCTS_SHA, "changed adduct axis")
    names = raw.decode().splitlines()
    _require(
        len(names) == ADDUCTS and len(set(vocab)) == len(vocab) and set(vocab) <= set(names),
        "unknown or duplicate adduct",
    )
    return np.array([(names.index(k), 1 if k.endswith("+") else -1) for k in vocab], dtype=np.int32)


@njit(cache=True)
def _select(offsets, starts, pmz, adduct, ce, mz, power):
    """Top fraction subject to maximal scan coverage. No pair matrix, binning or mass exclusions."""
    out = np.zeros((len(offsets) - 1, PEAKS, FEATURES), np.float32)
    for owner in range(len(out)):
        first, stop = offsets[owner], offsets[owner + 1]
        heap = [(False, 0.0, 0.0, np.int64(0), np.int64(0)) for _ in range(0)]
        for s in range(first, stop):
            a, b = starts[s], starts[s + 1]
            total = 0.0
            best = a
            for i in range(a, b):
                total += power[i]
                if power[i] > power[best] or (power[i] == power[best] and mz[i] < mz[best]):
                    best = i
            for i in range(a, b):
                # Ties prefer lower observed mass and then the earlier peak.
                entry = (i == best, power[i] / total, -mz[i], -i, s)
                if len(heap) < PEAKS:
                    heappush(heap, entry)
                elif heap[0] < entry:
                    heapreplace(heap, entry)
        heap.sort(reverse=True)
        for j in range(len(heap)):
            _, fraction, _, neg, s = heap[j]
            i = -neg
            row = out[owner, j]
            row[0] = mz[i]
            # Form the difference at measurement precision, including negative losses.
            row[1] = pmz[s] - mz[i]
            row[2] = pmz[s]
            row[3] = fraction
            row[4] = power[i]
            row[5] = s - first
            row[6] = adduct[s, 0]
            row[7] = adduct[s, 1]
            nce = 0
            for e in ce[s]:
                if not np.isnan(e):
                    row[10 + nce] = e
                    nce += 1
            row[8] = nce
            row[9] = stop - first
    return out


def encode(batch: panel_spectra.TrainingBatch) -> Ions:
    """Encode complete owners. Scan ordinals only express equality within an owner."""
    n = len(batch)
    offsets, starts = batch.owner_offsets, batch.peak_off
    _require(
        n > 0
        and offsets.ndim == 1
        and starts.shape == (n + 1,)
        and starts.dtype.kind in "iu"
        and offsets.dtype.kind in "iu"
        and offsets[0] == starts[0] == 0
        and offsets[-1] == n
        and (offsets[1:] > offsets[:-1]).all()
        and (starts[1:] > starts[:-1]).all()
        and starts[-1] == len(batch.mz) == len(batch.intensity)
        and all(x.shape == (n,) for x in (batch.mol_id, batch.adduct_id, batch.precursor_mz))
        and np.all(batch.mol_id[1:] >= batch.mol_id[:-1])
        and np.array_equal(offsets[1:-1], np.flatnonzero(np.diff(batch.mol_id)) + 1)
        and batch.adduct_id.dtype.kind in "iu"
        and batch.adduct_id.min() >= 0
        and batch.adduct_id.max() < len(batch._vocab)
        and batch.ce.shape == (n, 6)
        and not np.isinf(batch.ce).any()
        and all(
            v.ndim == 1 and (v > 0).all() and np.isfinite(v).all()
            for v in (batch.mz, batch.intensity, batch.precursor_mz)
        ),
        "invalid measured geometry",
    )
    values = _select(
        offsets.astype(np.int64, copy=False),
        starts.astype(np.int64, copy=False),
        np.asarray(batch.precursor_mz, np.float64),
        _adducts(batch._vocab)[batch.adduct_id],
        batch.ce,
        np.asarray(batch.mz, np.float64),
        batch.intensity,
    )
    valid = values[:, :, 0] > 0
    _require(
        np.isfinite(values).all()
        and np.array_equal(valid.sum(1), np.minimum(PEAKS, np.diff(starts[offsets]))),
        "incomplete or nonfinite ion rows",
    )
    return Ions(batch.owners, values, valid, _sha(values))
