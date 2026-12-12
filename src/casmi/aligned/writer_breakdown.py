"""Opt-in measured Writer V5 rows with extra responses on existing ion tokens.

The trained response distribution changes even when all native peaks survive.
Use for paired research reads with a fixed acquisition order and donor policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.aligned.pack import Acquired
from casmi.aligned.wdata import annotate, copy_peaks_lossless, hypothesis_rows, no_aug
from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig


def _queries(spectra, cfg, size):
    if not cfg.lossless or not (0 < cfg.spectra < ABSENT) or cfg.peaks < no_aug(1)[0][0]:
        raise ValueError("Expected lossless Writer geometry with the native per-scan quota")
    queries = []
    for q in spectra:
        ids = np.asarray(q[: cfg.spectra])
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= size
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Expected unique in-range measured scan rows")
        queries.append(ids.astype(np.int64, copy=True))
    if not queries:
        raise ValueError("Expected at least one measured query")
    return queries


def _uncapped(src, ids):
    """Run the native alignment before either quota, one query at a time."""
    k = len(ids)
    sizes = src.peak_off[ids + 1] - src.peak_off[ids]
    n = int(sizes.sum())
    caps, floors, _ = no_aug(k, int(sizes.max()))
    slots = np.full((1, n), ABSENT, np.uint8)
    mz = np.zeros((1, n), np.float32)
    sw = np.zeros((1, n, k), np.float32)
    copy_peaks_lossless(
        0,
        ids,
        caps,
        floors,
        src.peak_off,
        src.p_mz,
        src.p_w,
        src.s_adduct,
        src.s_ce,
        src.s_pmz,
        np.empty((1, k), np.int16),
        np.empty((1, k, src.s_ce.shape[1]), np.float32),
        np.empty((1, k), np.float32),
        slots,
        mz,
        np.empty_like(mz),
        sw,
    )
    count = int(np.count_nonzero(slots[0] != ABSENT))
    return slots[0, :count], mz[0, :count], sw[0, :count]


def _unique(slots, mz):
    """Join only unambiguous native (representative scan, exact float32 m/z) keys."""
    keys = (slots.astype(np.uint64) << 32) | mz.view(np.uint32)
    key, pos, count = np.unique(keys, return_index=True, return_counts=True)
    return key[count == 1], pos[count == 1]


def _complete(v, i, src, ids, pool):
    k = len(ids)
    ad = src.s_adduct[ids]
    cap = int(no_aug(1)[0][0])
    cutoff = np.zeros(k, np.float32)
    for j, r in enumerate(ids):
        start, end = src.peak_off[r : r + 2]
        if end - start >= cap and np.count_nonzero(ad == ad[j]) > 1:
            # Stable ties at rank 128 cannot certify an unused observation.
            cutoff[j] = np.partition(src.p_w[start:end], -cap)[-cap]
    if not cutoff.any():
        return
    slots, mz, weights = _uncapped(pool, ids)
    n = int(np.count_nonzero(v["p_slot"][i] != ABSENT))
    base, left = _unique(v["p_slot"][i, :n], v["p_mz"][i, :n])
    other, right = _unique(slots, mz)
    _, a, b = np.intersect1d(base, other, assume_unique=True, return_indices=True)
    dst = left[a]
    original = v["p_sw"][i, dst, :k]
    proposed = weights[right[b]]
    agree = np.all((original == 0) | (original == proposed), axis=1)
    # A changed assignment on any occupied slot invalidates the entire match.
    add = agree[:, None] & (original == 0) & (proposed > 0) & (proposed < cutoff)
    row, slot = np.nonzero(add)
    v["p_sw"][i, dst[row], slot] = proposed[row, slot]


@dataclass(frozen=True)
class Breakdown:
    """Prepare a measured batch once, then reuse it for blind and formula reads.

    Use `source` and the corresponding local `spectra` for native analog
    retrieval. Each `rows()` call returns independent writable arrays ready
    for analog context filling, with the same fields as `hypothesis_rows`.
    """

    source: Acquired
    spectra: list[np.ndarray]
    _template: dict[str, np.ndarray]

    @classmethod
    def _prepare(cls, src, config, ids, pool):
        v = hypothesis_rows(src, config, ids, None)
        for i, q in enumerate(ids):
            _complete(v, i, src, q, pool)
        return cls(src, ids, v)

    @classmethod
    def from_acquired(cls, source: Acquired, config: WriterConfig, spectra):
        """Recover only the responses present in an already packed acquisition."""
        ids = _queries(spectra, config, len(source.s_pmz))
        return cls._prepare(source, config, ids, source)

    @classmethod
    def from_raw(cls, store, config: WriterConfig, spectra, vocab):
        """Build both views from the same SpectrumStore rows, preserving caller slot order."""
        physical = _queries(spectra, config, len(store.precursor_mz))
        rows = np.unique(np.concatenate(physical))
        ids = [np.searchsorted(rows, q) for q in physical]
        src = Acquired.of(store, rows, vocab, peaks=config.peaks)
        # Select at the original intensity precision for native tokens, even
        # if the full-view float32 weights would break a tie differently.
        sizes = store.peak_off[rows + 1] - store.peak_off[rows]
        widest = int(sizes.max())
        pool = Acquired.of(store, rows, vocab, peaks=widest) if widest > config.peaks else src
        return cls._prepare(src, config, ids, pool)

    def rows(self, formulas: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Return fresh measurement tensors, with native isotope annotation if requested."""
        v = {key: value.copy() for key, value in self._template.items()}
        if formulas is not None:
            if formulas.shape != (len(self.spectra), N_ELEMENTS):
                raise ValueError("Expected one formula count vector per query")
            for i, formula in enumerate(formulas):
                annotate(v, i, formula, self.source.adduct_deltas, isotopes=True)
        return v
