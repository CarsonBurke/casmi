"""CPU preparation for SetRank's structural edges and acquisition summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from casmi.spectra import SpectrumStore

MAX_CANDIDATES = 128
SHARED_SCAFFOLD = 1
ONE_EDIT = 2
TWO_EDITS = 4
EDIT_MEASURED = 8


def pair_features(fingerprints: np.ndarray, scaffolds: Sequence[str | None],
                  edit_distances: Mapping[tuple[int, int], int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two uint8 matrices for one set of cached Morgan fingerprints and Murcko scaffolds.

    `edit_distances` covers pairs whose edit distance is available under a
    declared edit vocabulary. A measured distance above two is distinct from
    an unmeasured pair. Empty Murcko scaffolds carry no shared-ring evidence.
    """
    from casmi.chem import tanimoto

    n = len(scaffolds)
    if fingerprints.shape != (n, 32) or fingerprints.dtype != np.uint64 or n > MAX_CANDIDATES:
        raise ValueError(f"expected up to {MAX_CANDIDATES} rows of packed Morgan r2/2048 fingerprints")
    similarity = np.rint(tanimoto(fingerprints, fingerprints) * 255).astype(np.uint8)
    scaffold = np.array([s or "" for s in scaffolds], dtype=str)
    same = (scaffold[:, None] == scaffold) & (scaffold[:, None] != "")
    flags = same.astype(np.uint8) * SHARED_SCAFFOLD
    for (i, j), distance in (edit_distances or {}).items():
        if not (0 <= i < j < n and distance >= 1):
            raise ValueError("provide positive distances for upper-triangle candidate pairs")
        category = {1: ONE_EDIT, 2: TWO_EDITS}.get(distance, 0)
        flags[i, j] |= EDIT_MEASURED | category
        flags[j, i] |= EDIT_MEASURED | category
    return similarity, flags


def spectrum_regime(store: SpectrumStore, scans: Sequence[int]) -> np.ndarray:
    """Observed scan count, median precursor m/z and median Shannon peak entropy."""
    if not len(scans):
        return np.array([0, np.nan, np.nan], dtype=np.float32)
    precursor = store.precursor_mz[np.asarray(scans)]
    precursor = precursor[np.isfinite(precursor) & (precursor > 0)]
    entropies = []
    for scan in scans:
        _, intensity = store.peaks(scan)
        positive = intensity[np.isfinite(intensity) & (intensity > 0)].astype(np.float64)
        if len(positive):
            p = positive / positive.sum()
            entropies.append(-np.dot(p, np.log(p)))
    return np.array([len(scans), np.median(precursor) if len(precursor) else np.nan,
                     np.median(entropies) if entropies else np.nan], dtype=np.float32)
