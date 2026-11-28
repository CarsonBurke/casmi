"""Bounded resident graph pages for native Forward scoring."""

from __future__ import annotations

import time
from math import prod
from types import SimpleNamespace

import numpy as np
import torch

from casmi.batchbuf import TORCH_DTYPES
from casmi.cuda_graph import compiled
from casmi.e2s.gpumatch import SCALE
from casmi.e2s.kpack import CODE_GROUP, PackedSpectra, gather_into, layout_of
from casmi.forward.data import BatchOverflow, BatchShape, pack_greedy
from casmi.forward.resident import RECORDS, ResidentCollator, ResidentSpectra, expand_native, ragged_shape
from casmi.forward.resident_data import SpectrumRows
from casmi.molstore import GROUPS, MolStore

_RECORD_BYTES = tuple((group, sum(np.dtype(dtype).itemsize * prod(dims) for dtype, dims in cols.values()))
                      for group, cols in GROUPS.items() if group is not None)


def _pages(store: MolStore, mols: np.ndarray, ends: np.ndarray, budget: int):
    """Split at the existing batch boundaries. Repeated rows conservatively count against the budget."""
    atoms = store.atom_off[mols + 1] - store.atom_off[mols]
    size = atoms ** 2 + len(RECORDS) * np.dtype(np.int64).itemsize
    for group, width in _RECORD_BYTES:
        off = getattr(store, group)
        size += width * (off[mols + 1] - off[mols])
    offsets = np.r_[0, ends]
    sizes = np.r_[0, np.cumsum(size)][offsets]
    start = 0
    while start < len(ends):
        stop = max(start + 1, int(np.searchsorted(sizes, sizes[start] + budget, side="right")) - 1)
        yield offsets[start], offsets[start + 1:stop + 1]
        start = stop


def _graph_page(store: MolStore, rows: np.ndarray, threads: int, budget: int):
    offsets = layout_of(store, rows)
    fields = {name: (np.dtype(dtype), (int(offsets[group][-1]), *dims))
              for group, cols in GROUPS.items() if group is not None for name, (dtype, dims) in cols.items()}
    fields["code"] = np.dtype(np.uint8), (int(offsets[CODE_GROUP][-1]),)
    if sum(dtype.itemsize * prod(dims) for dtype, dims in fields.values()) + sum(
            col.nbytes for col in offsets.values()) > budget:
        raise BatchOverflow("resident graph page exceeds its memory budget")
    records = {name: np.empty(dims, dtype=dtype) for name, (dtype, dims) in fields.items()}
    gather_into(store, rows, records, offsets, sort_formulas=False, threads=threads)
    if records["formula_mass"].max(initial=0) >= SCALE / 2:
        raise ValueError("resident formula mass exceeds the matching stride")
    return SimpleNamespace(**offsets, **records)


def resident_batches(store: MolStore, spectra, shape: BatchShape, units, costs: np.ndarray, device, *,
                     max_peaks: int, intensity_power: float, workers: int,
                     max_record_bytes: int = 128 << 20, profile: dict | None = None):
    """Yield native Forward views and owners in the original PackedItems order.

    Each page gathers its distinct graphs in native formula order and expands the scheduled inputs on the GPU.
    The matching search uses complete windows. An overfull batch splits without dropping any candidate-scan pairs.
    """
    if not units:
        return
    if max_record_bytes < 1 or workers < 1:
        raise ValueError("resident graph memory and worker count must be positive")
    started = time.monotonic()
    m = np.fromiter((row for _, row, _ in units), dtype=np.int64, count=len(units))
    owners = np.fromiter((owner for owner, _, _ in units), dtype=np.int64, count=len(units))
    lengths = np.fromiter((len(ids) for _, _, ids in units), dtype=np.int64, count=len(units))
    starts = np.r_[0, np.cumsum(lengths)]
    s = np.array(sorted({scan for _, _, ids in units for scan in ids}), dtype=np.int64)
    positions = {scan: i for i, scan in enumerate(s.tolist())}
    acquisitions = np.fromiter((positions[scan] for _, _, ids in units for scan in ids), dtype=np.int64, count=starts[-1])
    packed = PackedSpectra.build(SpectrumRows(spectra, s), max_peaks=max_peaks, power=intensity_power,
                                 features=bool(shape.peak_feats))
    if not (np.abs(packed.charge) == 1).all():
        raise ValueError("resident matching requires singly charged spectra")
    if packed.mz.max(initial=0) >= SCALE / 2:
        raise ValueError("resident peak m/z exceeds the matching stride")
    resident_spectra = ResidentSpectra(packed, device)
    if profile is not None:
        profile.update(scan_setup_s=time.monotonic() - started, pages=0, page_setup_s=0.0, batch_attempts=0,
                       split_attempts=0, edge_overflows=0, window_overflows=0, expansion_wall_s=0.0,
                       first_expansion_s=0.0)

    capacity = 8 * shape.peaks
    ragged = ragged_shape(shape)
    dtypes = [(name, TORCH_DTYPES[np.dtype(dtype)]) for name, (dtype, _) in shape.fields().items()]

    def expand_fields(v):
        fields, overflow = expand_native(v, ragged, capacity)
        return {name: fields[name].to(dtype) for name, dtype in dtypes}, overflow

    gpu_expand = compiled(expand_fields, variants=1, fullgraph=True)

    def read(collator, mol_rows, scan_rows, scan_lengths, item_owners):
        try:
            desc, n = collator.descriptor_arrays(mol_rows, scan_rows, scan_lengths)
            started = time.monotonic()
            fields, overflow = gpu_expand(collator.compact(torch.from_numpy(desc).to(device)))
            edges, windows = overflow.tolist()
            if profile is not None:
                elapsed = time.monotonic() - started
                if profile["batch_attempts"] == 0:
                    profile["first_expansion_s"] = elapsed
                profile["batch_attempts"] += 1
                profile["expansion_wall_s"] += elapsed
                profile["edge_overflows"] += int(bool(edges))
                profile["window_overflows"] += int(bool(windows))
            if edges or windows:
                raise BatchOverflow("resident peak matching")
        except BatchOverflow:
            if profile is not None:
                profile["split_attempts"] += 1
            if len(mol_rows) == 1:
                if len(scan_rows) <= 1:
                    raise
                split = len(scan_rows) // 2
                yield from read(collator, mol_rows, scan_rows[:split], np.array([split]), item_owners)
                yield from read(collator, mol_rows, scan_rows[split:], np.array([len(scan_rows) - split]), item_owners)
            else:
                half = len(mol_rows) // 2
                split = int(scan_lengths[:half].sum())
                yield from read(collator, mol_rows[:half], scan_rows[:split], scan_lengths[:half], item_owners[:half])
                yield from read(collator, mol_rows[half:], scan_rows[split:], scan_lengths[half:], item_owners[half:])
            return
        yield {"views": fields, "owner": torch.from_numpy(np.repeat(item_owners, scan_lengths)), "n_spectra": n}

    for start, page_ends in _pages(store, m, pack_greedy(costs, shape.limits()), max_record_bytes):
        started = time.monotonic()
        stop = int(page_ends[-1])
        rows, compact_rows = np.unique(m[start:stop], return_inverse=True)
        graph = _graph_page(store, rows, workers, max_record_bytes)
        collator = ResidentCollator(graph, resident_spectra, shape, device, window_capacity=capacity)
        del graph
        if profile is not None:
            profile["pages"] += 1
            profile["page_setup_s"] += time.monotonic() - started
        for end in page_ends:
            yield from read(collator, compact_rows[:end - start], acquisitions[starts[start]:starts[end]],
                            lengths[start:end], owners[start:end])
            compact_rows = compact_rows[end - start:]
            start = end
        del collator
