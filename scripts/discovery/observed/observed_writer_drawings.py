"""Canonical spelling and native atom order for a shared, sparse proposal dictionary."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.discovery.observed_bundle import require


@dataclass(frozen=True)
class Result:
    columns: dict[str, np.ndarray]
    index: np.ndarray
    names: np.ndarray
    selected: np.ndarray


def gather(cols, rows):
    """Native CSR rows in the given order, including the empty subtable."""
    out = {"status": cols["status"][rows]}
    for key, arrays in (("atom_off", ("atom",)), ("bond_off", ("bond", "bond_feat"))):
        src = cols[key]
        sizes = src[rows + 1] - src[rows]
        offsets = out[key] = np.zeros(len(rows) + 1, np.int64)
        np.cumsum(sizes, out=offsets[1:])
        pos = np.arange(offsets[-1], dtype=np.int64)
        pos += np.repeat(src[rows] - offsets[:-1], sizes)
        for field in arrays:
            out[field] = cols[field][pos]
    return out


def subset(result, slots):
    """Extract a proposal branch. Its support still refers to the same input dictionary."""
    block = result.index[:, slots]
    require(block.ndim == 2, "expected a proposal column slice")
    counts = np.bincount(block.reshape(-1), minlength=len(result.selected) + 1)
    keep = np.flatnonzero(counts[1:])
    remap = np.zeros(len(counts), np.int32)
    remap[keep + 1] = np.arange(1, len(keep) + 1, dtype=np.int32)
    return Result(gather(result.columns, keep), remap[block], result.names[:, slots], result.selected[keep])


def render(raw, off, indices, *, workers=1):
    """One-based addresses into distinct certificates. Invalid spellings cost their slots."""
    from scripts.discovery import observed_writer_records as records

    require(
        raw.ndim == off.ndim == 1
        and raw.dtype == np.int32
        and off.dtype == np.int64
        and len(off) > 0
        and off[0] == 0
        and off[-1] == len(raw)
        and np.all(off[1:] > off[:-1])
        and indices.ndim == 2
        and indices.dtype == np.int32
        and (indices >= 0).all()
        and (indices < len(off)).all()
        and workers >= 1,
        "invalid proposal dictionary",
    )
    selected, inverse = np.unique(indices.reshape(-1), return_inverse=True)
    # Sentinel need not occur in a full menu.
    skip = int(len(selected) > 0 and selected[0] == 0)
    selected = selected[skip:].astype(np.int64) - 1
    texts, cols = records.read(raw, off, selected, workers)
    active = np.asarray(texts, dtype=object)
    good = active != ""
    require(
        active.shape == selected.shape and cols["status"].shape == (good.sum(),) and not cols["status"].any(),
        "incorrect drawing projection",
    )
    kept = active[good]
    require(len(set(kept)) == len(kept), "duplicate valid drawing in joint proposal dictionary")
    take = np.zeros(len(active) + skip, np.int32)
    take[skip:][good] = np.arange(1, len(kept) + 1, dtype=np.int32)
    index = take[inverse].reshape(indices.shape)
    names = np.concatenate((np.array([""], dtype=object), kept))[index]
    return Result(cols, index, names, selected[good])


def columns(raw, off, indices, *, workers=1):
    result = render(raw, off, indices, workers=workers)
    return result.columns, result.index
