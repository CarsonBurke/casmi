"""Quarantine hidden acquisitions from proposed Iso-RAG donor rows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from casmi.data.mirrors import ICOS, PROCESSED_MIN_PEAKS, TOL, subset_copy

if TYPE_CHECKING:
    from casmi.spectra import SpectrumStore


def _rows(rows: Sequence[int] | np.ndarray, size: int) -> np.ndarray:
    values = np.asarray(rows)
    if values.ndim != 1 or (values.size and (
        values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= size
    )):
        raise ValueError("copy screening requires physical rows in their spectrum store")
    return np.unique(values.astype(np.int64, copy=False))


@njit(cache=True)
def _retain(rows, source_offsets, source_mz, source_intensity, offsets, mz, intensity):
    for i, row in enumerate(rows):
        a, b = source_offsets[row], source_offsets[row + 1]
        dst = offsets[i] - a
        previous = -np.inf
        for j in range(a, b):
            mass, weight = source_mz[j], source_intensity[j]
            if not np.isfinite(mass) or not np.isfinite(weight) or weight < 0 or mass < previous:
                raise ValueError("copy screening requires finite intensities and sorted finite masses")
            mz[dst + j] = mass
            intensity[dst + j] = weight
            previous = mass


@njit(cache=True)
def _equal_peaks(a, b, wa, wb):
    dot, aa, bb = 0.0, 0.0, 0.0
    for i in range(len(a)):
        if b[i] < a[i] - TOL or b[i] > a[i] + TOL:
            return False
        x, y = np.float64(wa[i]), np.float64(wb[i])
        dot += x * y
        aa += x * x
        bb += y * y
    return dot >= ICOS * np.sqrt(max(aa * bb, 1e-300))


@njit(cache=True)
def _root(parent, i):
    while i != parent[i]:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def _anchor(mz, sorted_mz):
    """Every containing list must appear in the smallest of these postings."""
    lo, hi = 0, len(sorted_mz)
    last = len(mz) - 1
    for peak in (mz[0], mz[last // 2], mz[last]):
        left = np.searchsorted(sorted_mz, peak - TOL, side="left")
        right = np.searchsorted(sorted_mz, peak + TOL, side="right")
        if right - left < hi - lo:
            lo, hi = left, right
    return lo, hi


SUBSET_PREC_TOL = 0.05  # Da: precursor m/z gate for >=8-peak subset_copy (prevents cross-mass snowballing)


@njit(cache=True)
def _quarantine(offsets, mz, intensity, sorted_mz, posting_rows, n_hidden, prec, mode, prec_tol):
    n = len(offsets) - 1
    parent = np.arange(n, dtype=np.int64)
    seen = np.full(n, -1, dtype=np.int64)
    for here in range(n):
        a, b = offsets[here], offsets[here + 1]
        size = b - a
        if not size:
            continue
        small = mz[a:b]
        lo, hi = _anchor(small, sorted_mz)
        for j in range(lo, hi):
            other = posting_rows[j]
            if seen[other] == here:
                continue
            seen[other] = here
            c, d = offsets[other], offsets[other + 1]
            larger = d - c
            # Equal-sized raw lists with unresolved peaks can contain each other in only one direction.
            if other == here or larger < size or (size < PROCESSED_MIN_PEAKS and
                                                   (larger != size or other < here)):
                continue
            if size >= PROCESSED_MIN_PEAKS:
                # Never allow asymmetric ref-ref subset containment to snowball unrelated clusters;
                # equal-size ref-ref copies still close indirect copies of the same peak list.
                if here >= n_hidden and other >= n_hidden and larger != size:
                    continue
                if mode[here] != 0 and mode[other] != 0 and mode[here] != mode[other]:
                    continue
                ph, po = prec[here], prec[other]
                if np.isfinite(ph) and np.isfinite(po) and abs(ph - po) > prec_tol:
                    continue
            root, other_root = _root(parent, here), _root(parent, other)
            if root == other_root:
                continue
            big = mz[c:d]
            is_copy = (subset_copy(small, big) if size >= PROCESSED_MIN_PEAKS else
                       _equal_peaks(small, big, intensity[a:b], intensity[c:d]))
            if is_copy:
                parent[max(root, other_root)] = min(root, other_root)

    return np.array([_root(parent, i) < n_hidden for i in range(n_hidden, n)])


def _extract_precursor_and_mode(
    store: SpectrumStore,
    rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract float64 precursor m/z (NaN if absent) and int8 polarity (+1/-1/0 if absent)."""
    n = len(rows)
    raw_prec = getattr(store, "precursor_mz", None)
    if raw_prec is not None:
        prec = np.asarray(raw_prec, dtype=np.float64)[rows]
    else:
        prec = np.full(n, np.nan, dtype=np.float64)

    mode = np.zeros(n, dtype=np.int8)
    meta = getattr(store, "meta", None)
    if meta is not None and "mode" in meta.columns:
        raw_mode = meta["mode"].to_numpy()[rows]
        mode = np.where(raw_mode == "positive", 1, np.where(raw_mode == "negative", -1, 0)).astype(np.int8)
    return prec, mode


def quarantine_donors(
    query_store: SpectrumStore,
    reference_store: SpectrumStore,
    hidden_rows: Sequence[int] | np.ndarray,
    proposed_rows: Sequence[int] | np.ndarray,
    *,
    prec_tol: float = SUBSET_PREC_TOL,
) -> np.ndarray:
    """Return sorted vetoed donor IDs under the precursor/polarity-gated acquisition copy predicates.

    All supplied hidden scans participate together. A donor is vetoed if it
    matches a hidden scan (or shares an equal-length copy component with one):
      - For ``>= 8`` peaks (``subset_copy``), edges are gated on precursor m/z
        proximity (``|q_prec - r_prec| <= prec_tol``, default ``0.05 Da``) and
        same polarity when metadata is present, and asymmetric ref-to-ref
        subset edges are disallowed so unrelated molecules cannot snowball into
        giant transitive components.
      - For ``< 8`` peaks (including 1 peak), exact equal-length intensity-
        aligned matching (``TOL = 1 mDa``, ``ICOS >= 0.99``) applies.
    """
    query = _rows(hidden_rows, len(query_store))
    ref = _rows(proposed_rows, len(reference_store))
    if not len(query) or not len(ref):
        return np.empty(0, np.int64)

    lengths = np.concatenate((query_store.peak_off[query + 1] - query_store.peak_off[query],
                              reference_store.peak_off[ref + 1] - reference_store.peak_off[ref]))
    offsets = np.empty(len(lengths) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    mz = np.empty(offsets[-1], np.float64)
    intensity = np.empty(offsets[-1], np.float32)
    split = len(query)
    _retain(query, query_store.peak_off, query_store.mz, query_store.intensity, offsets[:split + 1], mz, intensity)
    _retain(ref, reference_store.peak_off, reference_store.mz, reference_store.intensity, offsets[split:], mz, intensity)
    q_prec, q_mode = _extract_precursor_and_mode(query_store, query)
    r_prec, r_mode = _extract_precursor_and_mode(reference_store, ref)
    prec = np.concatenate((q_prec, r_prec))
    mode = np.concatenate((q_mode, r_mode))
    order = np.argsort(mz)
    posting_rows = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)[order]
    veto = _quarantine(offsets, mz, intensity, mz[order], posting_rows, split, prec, mode, float(prec_tol))
    if query_store.path.resolve() == reference_store.path.resolve():
        veto |= np.isin(ref, query, assume_unique=True)
    return ref[veto]
