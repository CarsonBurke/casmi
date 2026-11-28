"""Rebuild a native forward batch from resident compact molecule and spectrum records."""

from __future__ import annotations

from math import prod

import numpy as np
import torch

from casmi.batchbuf import TORCH_DTYPES
from casmi.e2s.gpumatch import expand, match, segments
from casmi.e2s.kpack import CODE_GROUP, RaggedShape
from casmi.forward.data import BatchOverflow, BatchShape, pack_rows
from casmi.molstore import GROUPS

RECORDS = tuple((offset, tuple(cols)) for offset, cols in GROUPS.items() if offset is not None) + ((CODE_GROUP, ("code",)),)
CAPACITY = ("atoms", "bonds", "frags", "formulas", "codes")
CONDITIONS = {
    "s_adduct": "adduct_id", "s_lib": "lib_id", "s_domain": "domain_id", "s_charge": "charge",
    "s_ce": "ce", "s_pmz": "precursor_mz", "s_carrier_mass": "carrier_mass", "s_carrier_h": "carrier_h",
}


def ragged_shape(shape: BatchShape) -> RaggedShape:
    """Compact capacities that cover every placement admitted by the native shape."""
    return RaggedShape(
        rows=shape.rows, row_len=shape.row_len, chunks=shape.chunks, chunk_len=shape.chunk_len,
        mols=shape.mols, atoms=shape.tokens, bonds=shape.bonds, formulas=shape.formulas, frags=shape.slots,
        codes=128 * shape.tokens, uspectra=shape.spectra, upeaks=shape.peaks, spectra=shape.spectra,
        item_rows=shape.item_rows, pairs=shape.pairs, peaks=shape.peaks, edges=shape.edges, peak_feats=shape.peak_feats,
    )


def _upload(value: np.ndarray, device, *, dummy: bool = False) -> torch.Tensor:
    if value.dtype == np.uint64:
        value = value.view(np.int64)
    source = torch.from_numpy(np.asarray(value))
    if not dummy:
        return source.to(device)
    table = torch.empty((len(value) + 1, *value.shape[1:]), dtype=source.dtype, device=device)
    table[0].zero_()
    table[1:].copy_(source)
    return table


class ResidentSpectra:
    """Spectrum columns uploaded once and shared by all molecule pages."""

    def __init__(self, spectra, device):
        self.device = torch.device(device)
        self.off, self.kept = spectra.off, spectra.kept
        self.device_off = _upload(spectra.off, self.device)
        self.conditions = {key: _upload(getattr(spectra, src), self.device) for key, src in CONDITIONS.items()}
        self.peaks = {key: _upload(value, self.device, dummy=True) for key, value in
                      (("p_mz", spectra.mz), ("p_w", spectra.w), ("p_feat", spectra.feat)) if value is not None}


class ResidentCollator:
    """Keep the registered ragged columns resident and transfer only fixed-size batch descriptors."""

    def __init__(self, store, spectra, shape: BatchShape, device, *, window_capacity: int):
        if window_capacity < 1:
            raise ValueError("resident matching requires a positive raw-window capacity")
        self.shape, self.device = ragged_shape(shape), torch.device(device)
        scan = spectra if isinstance(spectra, ResidentSpectra) else ResidentSpectra(spectra, self.device)
        if scan.device != self.device:
            raise ValueError("resident spectra and molecules must share a device")
        if shape.peak_feats and "p_feat" not in scan.peaks:
            raise ValueError("peak-feature collation requires the matching packed spectrum columns")
        self.window_capacity = window_capacity
        layout, self.nbytes = shape.layout()
        self.views = tuple((name, lo, lo + prod(dims) * dtype.itemsize, TORCH_DTYPES[dtype], dims)
                           for name, (dtype, dims, lo) in layout.items())
        self.mol_offsets = {name: getattr(store, name) for name, _ in RECORDS}
        self.peak_offsets, self.kept = scan.off, scan.kept
        self.device_offsets = {name: _upload(off, self.device) for name, off in self.mol_offsets.items()}
        self.device_peaks = scan.device_off
        self.records = {key: _upload(getattr(store, key), self.device, dummy=True) for _, fields in RECORDS for key in fields}
        self.conditions, self.peaks = scan.conditions, scan.peaks

    def descriptor(self, items: list[tuple[int, list[int]]]) -> tuple[np.ndarray, int]:
        """Native batch order, including separate slots for repeated molecule records."""
        mols = np.asarray([m for m, _ in items], np.int64)
        spectra = np.fromiter((s for _, ids in items for s in ids), np.int64)
        return self.descriptor_arrays(mols, spectra, np.array([len(ids) for _, ids in items]))

    def descriptor_arrays(self, mols: np.ndarray, spectra: np.ndarray, scans_per_mol: np.ndarray):
        """Place an ordered native batch from flat row arrays."""
        sh = self.shape
        n, ns = len(mols), len(spectra)
        if not n or not ns or n > sh.mols or ns >= sh.spectra:
            raise BatchOverflow("molecules or spectra")
        if not self.kept[spectra].all():
            raise ValueError("the resident spectrum store is missing a requested acquisition")
        atom, bond, frag, formula, code = (off[mols + 1] - off[mols] for off in self.mol_offsets.values())
        peak = self.peak_offsets[spectra + 1] - self.peak_offsets[spectra]
        im = np.repeat(np.arange(n), scans_per_mol)
        if (bond.sum() > sh.bonds or formula.sum() > sh.formulas or code.sum() > sh.codes or
                formula[im].sum() >= sh.item_rows or frag[im].sum() >= sh.pairs or peak.sum() >= sh.peaks):
            raise BatchOverflow("native batch dimensions")
        row, off = pack_rows(atom + 1, sh.row_len, sh.rows)
        order = np.lexsort((off, row))
        row_total = np.bincount(row, weights=frag, minlength=sh.rows).astype(np.int64)
        row_padded = (row_total + sh.chunk_len - 1) // sh.chunk_len * sh.chunk_len
        if row_padded.sum() > sh.frags:
            raise BatchOverflow("fragment slots")
        slot = np.empty(n, np.int64)
        slot[order] = ((np.cumsum(row_padded) - row_padded - np.cumsum(row_total) + row_total)[row[order]]
                       + np.cumsum(frag[order]) - frag[order])
        chunk_row = np.repeat(np.arange(sh.rows), row_padded // sh.chunk_len)

        descriptor = np.zeros(2 + 7 * sh.mols + 3 * sh.spectra + sh.chunks, np.int32)
        descriptor[:2] = n, ns
        m_end = 2 + 7 * sh.mols
        descriptor[2:m_end].reshape(7, sh.mols)[:, :n] = (mols, row * sh.row_len + off, atom, bond, frag, formula, slot)
        s_end = m_end + 3 * sh.spectra
        descriptor[m_end:s_end].reshape(3, sh.spectra)[:, :ns] = (spectra, im, peak)
        descriptor[s_end:s_end + len(chunk_row)] = chunk_row
        return descriptor, ns

    def compact(self, descriptor: torch.Tensor) -> dict[str, torch.Tensor]:
        sh = self.shape
        m_end = 2 + 7 * sh.mols
        s_end = m_end + 3 * sh.spectra
        mols, tok0, atom, bond, frag, formula, slot = descriptor[2:m_end].reshape(7, sh.mols).unbind()
        spec, im, peak = descriptor[m_end:s_end].reshape(3, sh.spectra).unbind()
        mols, spec = mols.long(), spec.long()
        v = {"n": descriptor[:2].long(), "m_tok0": tok0, "m_atoms": atom, "m_bonds": bond, "m_frags": frag,
             "m_formulas": formula, "m_slot0": slot, "chunk_row": descriptor[s_end:], "i_mol": im,
             "i_spec": torch.arange(sh.spectra, device=descriptor.device, dtype=torch.int32), "s_peaks": peak}
        for (offset, fields), limit, lens in zip(RECORDS, CAPACITY, (atom, bond, frag, formula, atom * atom), strict=True):
            group, local, valid, _ = segments(lens.long(), getattr(sh, limit))
            rows = torch.where(valid, self.device_offsets[offset][mols[group]] + local + 1, 0)
            for key in fields:
                v[key] = self.records[key][rows]
        for key, table in self.conditions.items():
            v[key] = table[spec]
        group, local, valid, _ = segments(peak.long(), sh.upeaks)
        rows = torch.where(valid, self.device_peaks[spec[group]] + local + 1, 0)
        v.update({key: table[rows] for key, table in self.peaks.items()})
        return v

    def expand(self, descriptor: torch.Tensor):
        return expand_native(self.compact(descriptor), self.shape, self.window_capacity)

    def flatten(self, fields: dict[str, torch.Tensor]) -> torch.Tensor:
        result = torch.empty(self.nbytes, device=self.device, dtype=torch.uint8)
        for name, lo, hi, dtype, shape in self.views:
            result[lo:hi].view(dtype).view(shape).copy_(fields[name])
        return result


def expand_native(compact, shape: RaggedShape, window_capacity: int):
    batch, matching = expand(compact, shape, native_order=True)
    edges, status = match(batch | matching, shape.edges, window_capacity=window_capacity)
    return batch | edges, torch.stack((status["edge_overflow"], status["hit_overflow"]))


class ResidentLoader:
    """Native planned batches and recursive overflow splits, with resident tensor construction."""

    def __init__(self, sampler, source, inputs, collator: ResidentCollator, compiled):
        self.sampler, self.source = sampler, source
        self.inputs, self.collator, self.compiled = inputs, collator, compiled

    @staticmethod
    def _rows(index: np.ndarray, rows: list[int]) -> np.ndarray:
        positions = np.searchsorted(index, rows)
        if (positions >= len(index)).any() or not np.array_equal(index[positions], rows):
            raise ValueError("a scheduled row is absent from the signed resident input store")
        return positions

    def _collate(self, batch):
        owners = self._rows(self.inputs.owners, [source.index for source, _ in batch])
        scans = self._rows(self.inputs.scans, [s for _, ids in batch for s in ids])
        ends = np.cumsum([len(ids) for _, ids in batch])[:-1]
        items = [(int(owner), part.tolist()) for owner, part in zip(owners, np.split(scans, ends), strict=True)]
        descriptor, n_spectra = self.collator.descriptor(items)
        fields, status = self.compiled(torch.from_numpy(descriptor).to(self.collator.device))
        edges, hits = status.tolist()
        if hits:
            raise RuntimeError(f"resident raw-window capacity exceeded by {hits} candidate rows")
        if edges:
            raise BatchOverflow("spectra")
        return {"buf": self.collator.flatten(fields), "n_spectra": n_spectra}

    def __iter__(self):
        from casmi.forward.data import MoleculeSource
        from casmi.forward.train import collate_fitting

        batches = self.sampler.batches()
        for i in range(self.sampler.skip, len(batches)):
            batch = [(MoleculeSource(self.source, m), spectra) for m, spectra in batches[i]]
            parts = collate_fitting(self._collate, batch)
            yield {"index": i, "parts": [packed for _, packed in parts]}
