"""Inverse-model batches assembled on the GPU from the compact stores of `casmi.inverse.store`.

`DeviceCollator.collate` writes the batch `casmi.inverse.data.InverseShape.collate` writes, byte for byte, into a
device buffer. The host plans the batch, which is small, sequential work: which spectra and molecules, the first-fit
packing of spectra and graphs into their token rows, the cross head's queries, and an index for every value. The
device moves the data: peaks, fingerprints, graph records and fragments are gathered from the stores held on it, and
the fragment evidence is computed there (`casmi.kernels.fragment_match`). One host-to-device copy carries the plan; no
step waits on the device. With `spectra_on_host` (training's default) the spectrum side of the stores stays in its
memory-mapped part files (page cache, no private copy) and the host gathers the batch's few peaks and annotations
into the plan's upload, which leaves the device's memory to the step. With `molecules_on_host` the molecule side
does the same: the host gathers the batch's fingerprint entries, graph records and fragments from the molecule parts'
maps into batch-local arrays (`MoleculeStore.gather`), its offsets rebased onto them, and the device stages gather
from those instead of the store, the same values in the same order.

Annotations come from the spectrum store, where every peak is annotated against its spectrum's structure's formula.
Training slots share that formula (same-formula decoys); a slot of another formula (near-mass or mined decoys, an
evaluation unit's empty slots) is annotated on the host, as the reference collate does, once per (spectrum, formula),
and the result can be cached by the caller (`fallback_key`) where batches repeat (evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from casmi.inverse.annotate import N_ANN, N_ELEMENTS, TOL_ABS, TOL_PPM, annotate_spectrum, ion_deltas
from casmi.inverse.data import InverseShape, cross_top, empty_batch, pack_first_fit
from casmi.inverse.store import ANN_BYTES, MoleculePart, SpectrumPart
from casmi.molgraph import BONDS_PER_TOKEN, HEADER, MAX_ATOMS
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT

F_ELEMENT, F_HS = 0, 2  # atom feature columns of a graph record (`casmi.inverse.fragments`)
UPLOAD_CHUNK = 1 << 27  # bytes per host-to-device copy of a store array
# Batches between unmappings of the host-placed stores' pages (`casmi.cache.release_random`): a batch touches ~10k
# pages of the molecule maps at random, which would otherwise stay mapped (file RSS) until every page of the
# maps is, ~8 GiB at S1's scale. The pages stay in the page cache; the call costs ~ms.
RELEASE_EVERY = 16
TORCH_DTYPE = {np.dtype(n): t for n, t in (("bool", torch.bool), ("uint8", torch.uint8), ("int8", torch.int8),
                                          ("int16", torch.int16), ("int32", torch.int32), ("int64", torch.int64),
                                          ("float16", torch.float16), ("float32", torch.float32),
                                          ("float64", torch.float64))}


def _to_device(parts: np.ndarray | list[np.ndarray], device) -> torch.Tensor:
    """A (memory-mapped) host array, or several concatenated along their first axis, on `device`: each copied into
    its slice in chunks, so no whole-array host copy is ever made."""
    parts = [np.asarray(a) for a in (parts if isinstance(parts, list) else [parts])]
    first = parts[0]
    assert all(a.dtype == first.dtype and a.shape[1:] == first.shape[1:] for a in parts), "parts of one array"
    out = torch.empty((sum(len(a) for a in parts), *first.shape[1:]), dtype=TORCH_DTYPE[first.dtype], device=device)
    if out.device.type == "meta":  # a collator that only plans (profiles): nothing is read
        return out
    flat, at = out.view(-1), 0
    step = max(1, UPLOAD_CHUNK // max(first.itemsize, 1))
    for a in parts:
        src = a.reshape(-1)
        for i in range(0, src.size, step):
            chunk = np.ascontiguousarray(src[i : i + step])
            flat[at + i : at + i + len(chunk)].copy_(torch.from_numpy(chunk))
        at += src.size
    return out


@dataclass
class DeviceBatch:
    """A collated batch in a device buffer: `ready` when its collation has run; the consumer records `free` once its
    own work reading the buffer is queued (`casmi.cuda_graph.StaticBatch.load`)."""

    buf: torch.Tensor
    ready: torch.cuda.Event | None
    free: torch.cuda.Event | None


class MoleculeStore:
    """Molecule parts of several structure tables, their values (fingerprint entries, graph records, fragments)
    concatenated on a device or, with `on_host`, left in the parts' own memory maps; on the host, each table row's
    molecule (`uid`, -1: not held) and the offsets and lengths the plan needs (fingerprint entries, records, atoms,
    bonds, fragments). On the host the collator gathers a batch's molecules into batch-local arrays (`gather`) that
    its plan uploads with the spectra's values, the offsets rebased onto them, so the device stages read the same
    values at other indices and write the same batch. On the host the values cost page cache instead of device
    memory: gathers are fast only while the parts stay cached; under host memory pressure they are random 4 KiB reads
    from disk, seconds a batch (`InverseTrainConfig.molecules_on_host`). With `resident` (`on_host` only) the values
    are read once into the process's own memory instead: anon, which page reclaim cannot drop (a GPU scope has no
    swap), at the parts' size in host memory for the process's life."""

    VALUES = ("fp_idx", "fp_val", "g_data", "f_lo", "f_cuts", "f_hi")

    def __init__(self, parts: dict[int, MoleculePart], table_rows: dict[int, int], device, on_host: bool = False,
                 resident: bool = False):
        if resident and not on_host:
            raise ValueError("a resident molecule store is a host store: pass on_host too")
        self.sources = sorted(parts)
        # The parts themselves only on the host: a device store keeps no reference to their maps, whose pages it
        # touched once to upload them (file RSS for the process's life otherwise).
        self.parts = [parts[s] for s in self.sources] if on_host else []
        self.on_host = on_host
        self.uid = {}
        base = 0
        fp_off, g_off, g_end, f_off, f_hi_off, bonds, atoms = [], [], [], [], [], [], []
        dev = {k: [] for k in self.VALUES}
        # Where each part starts in the concatenation: its first molecule and its first entry of each value array.
        self.first = {k: [] for k in ("uid", "fp", "g", "f", "h")}
        e = g = f = h = 0
        for source in self.sources:
            part = parts[source]
            for k, v in zip(self.first, (base, e, g, f, h), strict=True):
                self.first[k].append(v)
            rows = np.asarray(part.rows)
            uid = np.full(table_rows[source], -1, np.int64)
            uid[rows] = base + np.arange(len(rows))
            self.uid[source] = uid
            base += len(rows)
            fp_off.append(np.asarray(part.fp_off[:-1]) + e)
            offsets = np.asarray(part.g_off, np.int64)
            g_off.append(offsets[:-1] + g)
            g_end.append(offsets[1:] + g)
            data = part.g_data
            atoms.append(np.asarray(part.atoms, np.int64))
            bonds.append(np.asarray(part.bonds, np.int64))
            e += len(part.fp_idx)
            g += len(data)
            dev["fp_idx"].append(part.fp_idx)
            dev["fp_val"].append(part.fp_val)
            dev["g_data"].append(data)
            if "f_off" in part.arrays:
                f_off.append(np.asarray(part.f_off[:-1]) + f)
                hi = np.asarray(part.f_hi_off)
                f_hi_off.append(np.where(hi >= 0, hi + h, -1))
                f += len(part.f_lo)
                h += len(part.f_hi)
                dev["f_lo"].append(part.f_lo)
                dev["f_cuts"].append(part.f_cuts)
                dev["f_hi"].append(part.f_hi)
        self.first = {k: np.asarray(v, np.int64) for k, v in self.first.items()}
        self.n = base
        self.fp_off = np.r_[np.concatenate(fp_off), e].astype(np.int64)
        self.g_off = np.concatenate(g_off).astype(np.int64)
        self.g_end = np.concatenate(g_end).astype(np.int64)
        self.atoms = np.concatenate(atoms)
        self.bonds = np.concatenate(bonds)
        self.fragments = bool(f_off)
        if self.fragments:
            assert len(f_off) == len(self.sources), "every molecule part has fragments, or none"
            self.f_off = np.r_[np.concatenate(f_off), f].astype(np.int64)
            self.f_hi_off = np.concatenate(f_hi_off).astype(np.int64)
        if on_host:
            from casmi.cache import random_access

            for k, v in dev.items():  # `gather` concatenates parts' values: one dtype and shape, as on the device
                assert all(a.dtype == v[0].dtype and a.shape[1:] == v[0].shape[1:] for a in v), f"parts of one {k}"
            if resident:  # `gather` and `read_ahead` read `.arrays` alone; copies are not maps (no advice to give)
                self.parts = [SimpleNamespace(arrays={k: np.array(p.arrays[k]) for k in self.VALUES if k in p.arrays})
                              for p in self.parts]
            for part in self.parts:
                for k in self.VALUES:
                    if k in part.arrays:
                        random_access(part.arrays[k])
            self.dev = dict.fromkeys(self.VALUES)
            return
        self.dev = {k: _to_device(v, device) if v else None
                    for k, v in dev.items()}
        if self.dev["f_hi"] is not None and not len(self.dev["f_hi"]):
            self.dev["f_hi"] = torch.zeros(1, dtype=torch.int64, device=device)  # a valid pointer for the kernels

    def ids(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        out = np.empty(len(src), np.int64)
        for source in np.unique(src).tolist():
            m = src == source
            if source not in self.uid:
                raise KeyError(f"molecule source {source} is not in the store")
            out[m] = self.uid[source][rows[m]]
        if (out < 0).any():
            bad = np.flatnonzero(out < 0)[0]
            raise KeyError(f"molecule (source {src[bad]}, row {rows[bad]}) is not in the store")
        return out

    def nbytes(self) -> int:
        """Bytes held on the device (`on_host`: 0, the maps are page cache)."""
        return sum(t.numel() * t.element_size() for t in self.dev.values() if t is not None)

    def _spans(self, uid: np.ndarray, graphs: bool, fragments: bool) -> dict[str, tuple]:
        """Per value array, (its arrays, global starts, lengths, the parts' first entries) of molecules `uid`."""
        spans = {"fp": (("fp_idx", "fp_val"), self.fp_off[uid], self.fp_off[uid + 1] - self.fp_off[uid])}
        if graphs:
            spans["g"] = (("g_data",), self.g_off[uid], self.g_end[uid] - self.g_off[uid])
        if fragments:
            f_len = self.f_off[uid + 1] - self.f_off[uid]
            hi = self.f_hi_off[uid]
            spans["f"] = (("f_lo", "f_cuts"), self.f_off[uid], f_len)
            spans["h"] = (("f_hi",), np.maximum(hi, 0), np.where(hi >= 0, f_len, 0))
        return spans

    def gather(self, uid: np.ndarray, graphs: bool, fragments: bool) -> tuple[dict[str, np.ndarray],
                                                                               dict[str, np.ndarray]]:
        """(values, offsets) of molecules `uid` (`on_host`), each distinct molecule once: values, the batch-local
        arrays of their fingerprint entries, graph records (`graphs`) and fragments (`fragments`), read from the
        parts' maps; offsets, per position of `uid`, each molecule's first entry in them (`fp`, `g`, `f`, and `h`
        into `f_hi`, -1 where the molecule has no high words), as the device store's offsets index the store."""
        u, inv = np.unique(np.asarray(uid, np.int64), return_inverse=True)
        inv = inv.reshape(-1)
        part = np.searchsorted(self.first["uid"], u, side="right") - 1  # nondecreasing: the parts in order
        cut = np.searchsorted(part, np.arange(len(self.parts) + 1))
        values, offsets = {}, {}
        for key, (names, start, length) in self._spans(u, graphs, fragments).items():
            local = np.r_[0, np.cumsum(length)].astype(np.int64)
            pieces = {k: [] for k in names}
            for j, p in enumerate(self.parts):
                a, b = cut[j], cut[j + 1]
                n = int(local[b] - local[a])
                if not n:
                    continue
                # Entry t of the group: its molecule's part-local start plus t less the molecule's local start.
                at = np.repeat(start[a:b] - self.first[key][j] - (local[a:b] - local[a]), length[a:b])
                at += np.arange(n)
                for k in names:
                    pieces[k].append(np.asarray(p.arrays[k][at]))
            for k in names:
                ref = self.parts[0].arrays[k]
                values[k] = (pieces[k][0] if len(pieces[k]) == 1 else np.concatenate(pieces[k]) if pieces[k]
                             else np.zeros((0, *ref.shape[1:]), ref.dtype))
            offsets[key] = local[:-1][inv]
        if fragments:
            offsets["h"] = np.where(self.f_hi_off[uid] >= 0, offsets["h"], -1)
            if not len(values["f_hi"]):
                values["f_hi"] = np.zeros(1, values["f_hi"].dtype)  # a valid pointer for the kernels
        return values, offsets

    def read_ahead(self, src: np.ndarray, rows: np.ndarray, graphs: bool = True, fragments: bool = True) -> None:
        """Starts reading these molecules' values (graph records with `graphs`, fragments with `fragments` where the
        parts hold them) from the parts' maps into the page cache (`casmi.cache.read_ahead`), without waiting
        (`SpectrumSide.read_ahead`'s contract, for `on_host`): molecules not held are skipped."""
        if not self.on_host:
            return
        from casmi.cache import read_ahead

        src, rows = np.asarray(src, np.int64), np.asarray(rows, np.int64)
        uid = np.full(len(src), -1, np.int64)
        for source in np.unique(src).tolist():
            if source in self.uid and len(self.uid[source]):
                m = src == source
                table = self.uid[source]
                r = rows[m]
                uid[m] = np.where((r >= 0) & (r < len(table)), table[np.clip(r, 0, len(table) - 1)], -1)
        uid = np.unique(uid[uid >= 0])
        part = np.searchsorted(self.first["uid"], uid, side="right") - 1
        cut = np.searchsorted(part, np.arange(len(self.parts) + 1))
        for key, (names, start, length) in self._spans(uid, graphs, fragments and self.fragments).items():
            for j, p in enumerate(self.parts):
                a, b = cut[j], cut[j + 1]
                some = length[a:b] > 0  # an empty span's start may lie outside its part (narrow: no high words)
                if not some.any():
                    continue
                first = start[a:b][some] - self.first[key][j]
                for k in names:
                    read_ahead(p.arrays[k], first, first + length[a:b][some])


class SpectrumSide:
    """A spectrum part's arrays where the collator reads them: the plan's (offsets, base peaks, queries, formulas) in
    host memory, the values (peaks, annotations) on the device or, with `on_host`, in the part's own memory maps: the
    host gathers each batch's few values (`casmi.inverse.collate._Upload` stages them through its small pinned ring),
    and no private copy of them is made. Those reads are announced a batch ahead (`read_ahead`). The annotation table
    is the peaks', then the precursors', then one empty record (on the host, three arrays indexed as one:
    `ann_rows`)."""

    def __init__(self, part: SpectrumPart, n_spectra: int, device, on_host: bool):
        self.part, self.on_host = part, on_host
        self.row = np.full(n_spectra, -1, np.int64)
        self.row[np.asarray(part.spec)] = np.arange(len(part.spec))
        # Copies, not views of the maps: every batch reads them at random, and a page the cache has dropped is a
        # blocking read.
        self.peak_off = np.array(part.peak_off)
        self.base = np.array(part.base, np.int64)
        self.q_off = np.array(part.q_off)
        self.q_idx = np.array(part.q_idx)
        self.formula = np.array(part.formula)
        self.n_peaks = int(self.peak_off[-1])
        self.prec_base = self.n_peaks
        self.zero = self.n_peaks + len(part.spec)
        if on_host:
            from casmi.cache import random_access

            for a in (part.mz, part.inten, part.ann, part.ann_prec):
                random_access(a)
            return
        self.mz = _to_device(part.mz, device)
        self.inten = _to_device(part.inten, device)
        self.ann = _to_device([part.ann, part.ann_prec, np.zeros((1, ANN_BYTES), np.uint8)], device)

    def read_ahead(self, spec_ids) -> None:
        """Starts reading these spectra's values (peaks, annotations) from the part's maps into the page cache
        (`casmi.cache.read_ahead`), without waiting: call it for the next batch's spectra, so collating that batch
        finds them there instead of faulting them in a page at a time, each fault a blocking read under the GIL. Per
        batch and not once for the part: on a host whose page cache turns over, pages read ahead and not yet used
        are the first evicted (measured on this host: all 2.5 GB of a part's annotations read ahead at once, none
        of them left 10 s later). Nothing on the device."""
        if not self.on_host:
            return
        from casmi.cache import read_ahead

        p = self.row[np.asarray(spec_ids, np.int64)]
        p = p[p >= 0]
        first, end = self.peak_off[p], self.peak_off[p + 1]
        for a in (self.part.mz, self.part.inten, self.part.ann):
            read_ahead(a, first, end)
        read_ahead(self.part.ann_prec, p, p + 1)

    def ann_rows(self, idx: np.ndarray) -> np.ndarray:
        """Host annotation records (idx.shape, ANN_BYTES) of indices into the table (`on_host`)."""
        idx = np.asarray(idx, np.int64)
        out = np.zeros((*idx.shape, ANN_BYTES), np.uint8)
        peak = idx < self.prec_base
        prec = ~peak & (idx < self.zero)
        out[peak] = self.part.ann[idx[peak]]
        out[prec] = self.part.ann_prec[idx[prec] - self.prec_base]
        return out

    def nbytes(self) -> int:
        """Bytes held on the device (`on_host`: 0, the maps are page cache)."""
        if self.on_host:
            return 0
        return sum(t.numel() * t.element_size() for t in (self.mz, self.inten, self.ann))

    def sizes(self, spec_ids: np.ndarray, max_peaks: int, drop: np.ndarray | None = None) -> np.ndarray:
        """Tokens of each spectrum in a batch (`casmi.inverse.data.spectrum_sizes`): its condition token and its
        peaks after the top-`max_peaks` cut and, with `drop`, peak dropout."""
        p = self.row[np.asarray(spec_ids, np.int64)]
        assert (p >= 0).all(), "spectra outside the spectrum part"
        count = np.minimum(self.peak_off[p + 1] - self.peak_off[p], max_peaks)
        if drop is None:
            return 1 + count
        j = np.arange(max_peaks)
        keep = (j[None, :] < count[:, None]) & (~np.asarray(drop[:, :max_peaks], bool) |
                                                 (j[None, :] == self.base[p][:, None]))
        return 1 + keep.sum(1)


class _Upload:
    """A batch plan's host arrays packed into a page-locked buffer and moved to the device in one copy. Buffers are
    reused round-robin, each once the copy that last read it has run (a blocking event: the host sleeps, never
    spins, if it gets that far ahead)."""

    def __init__(self, device, slots: int = 3):
        self.device = device
        self.buffers: list[torch.Tensor | None] = [None] * slots
        self.events: list[torch.cuda.Event | None] = [None] * slots
        self.k = 0

    def send(self, items: list[tuple[str, np.ndarray]], stream) -> dict[str, torch.Tensor]:
        offsets, total = [], 0
        for _, a in items:
            offsets.append(total)
            total += -(-a.nbytes // 64) * 64
        total = max(total, 64)
        slot = self.k % len(self.buffers)
        self.k += 1
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        buf = self.buffers[slot]
        if buf is None or buf.numel() < total:
            buf = self.buffers[slot] = torch.empty(int(total * 1.25), dtype=torch.uint8, pin_memory=True)
        host = buf.numpy()
        for (_, a), o in zip(items, offsets, strict=True):
            host[o : o + a.nbytes] = a.reshape(-1).view(np.uint8)
        with torch.cuda.stream(stream):
            dev = torch.empty(total, dtype=torch.uint8, device=self.device)
            dev.copy_(buf[:total], non_blocking=True)
            event = self.events[slot] = torch.cuda.Event(blocking=True)
            event.record(stream)
        return {name: dev[o : o + a.nbytes].view(TORCH_DTYPE[a.dtype]).view(a.shape)
                for (name, a), o in zip(items, offsets, strict=True)}


@dataclass
class BatchPlan:
    """A batch as the host plans it (`DeviceCollator.plan`): the arrays the device reads (`items`, in one upload),
    which of them are whole fields of the batch (`host`), the gathers' sizes, and the molecules left out."""

    items: list[tuple[str, np.ndarray]]
    host: list[str]
    tokens: int = 0
    mols: int = -1  # -1: no molecules
    entries: int = 0
    graphs: int = 0
    graph_atoms: int = 0
    graph_bonds: int = 0
    fragments: int = 0
    fragment_atoms: int = 0
    pairs: int = 0
    annotate: bool = False
    fallback: bool = False
    dropped: int = 0

    def add(self, name: str, a: np.ndarray) -> None:
        self.items.append((name, np.ascontiguousarray(a)))


class DeviceCollator:
    """Batches of `shape` (`InverseShape.collate`'s, byte for byte) from a spectrum part and molecule store, written
    on `device` by a collation stream into a ring of `slots` device buffers."""

    def __init__(self, shape: InverseShape, spectra, side: SpectrumSide, mols: MoleculeStore | None, device,
                 slots: int = 2):
        part = side.part
        if shape.fragment_alternatives:
            raise NotImplementedError("fragment alternatives are collated on the host only")
        if shape.cross_peaks and part.manifest["recipe"]["cross_peaks"] != shape.cross_peaks:
            raise ValueError(f"spectrum part {part.path} has the queries of {part.manifest['recipe']['cross_peaks']} "
                             f"peaks, the shape {shape.cross_peaks}")
        if part.manifest["recipe"]["max_peaks"] != shape.peaks:
            raise ValueError(f"spectrum part {part.path} keeps {part.manifest['recipe']['max_peaks']} peaks, the shape "
                             f"{shape.peaks}")
        if shape.fragment_cuts and (mols is None or not mols.fragments):
            raise ValueError("fragment evidence needs molecule parts with fragments")
        self.shape, self.spectra, self.mols, self.device = shape, spectra, mols, torch.device(device)
        self.side = side
        self.layout, self.nbytes = shape.layout()
        self.template = torch.from_numpy(empty_batch(shape).copy()).to(device)
        self.stream = torch.cuda.Stream(device) if self.device.type == "cuda" else None
        self.ring = [torch.empty_like(self.template) for _ in range(slots)]
        self.free = [None] * slots
        self.k = 0
        self.upload = _Upload(device) if self.stream is not None else None
        self.fallback_cache: dict = {}
        from casmi.chem import ELEMENT_MASSES
        from casmi.kernels.fragment_match import log1p_table

        self.element_mass = torch.from_numpy(ELEMENT_MASSES).to(device)
        self.log1p = log1p_table(device)
        adducts = spectra.adducts
        self.charge, self.carrier = np.asarray(adducts.charge), np.asarray(adducts.carrier_mass, np.float64)
        if self.stream is not None:
            torch.cuda.synchronize(self.device)  # the stores' uploads, on the default stream, before any collation

    def sizes(self, spec_ids: np.ndarray, drop: np.ndarray | None = None) -> np.ndarray:
        return self.side.sizes(spec_ids, self.shape.peaks, drop)

    def read_ahead(self, spec_ids, mols: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """Announces a batch's spectra and, with `mols` = (src, rows), its molecules before it is collated
        (`SpectrumSide.read_ahead`, `MoleculeStore.read_ahead`)."""
        self.side.read_ahead(spec_ids)
        if mols is not None and self.mols is not None:
            sh = self.shape
            frag = bool(sh.fragment_cuts and sh.cross_peaks)
            self.mols.read_ahead(*mols, graphs=bool(sh.graph_rows) or frag, fragments=frag)

    # ------------------------------------------------------------------------------------------------ the plan

    def collate(self, spec_ids, mols: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                mol_hash: np.ndarray | None = None, target_hash: np.ndarray | None = None,
                drop: np.ndarray | None = None, formulas: np.ndarray | None = None,
                pair_mol: np.ndarray | None = None, pair_pos: np.ndarray | None = None,
                cross_only: np.ndarray | None = None, fallback_key=None) -> tuple[DeviceBatch, int]:
        """`InverseShape.collate(spectra, spec_ids, MoleculeData.batch(src, rows, slots), ...)` on the device, for
        `mols` = (src, rows, slots) and `mol_hash` their metric-key hashes (None: left zero); returns the batch and
        how many molecules it left out (beyond the graph rows)."""
        plan = self.plan(spec_ids, mols, mol_hash, target_hash, drop, formulas, pair_mol, pair_pos, cross_only,
                         fallback_key)
        return self.issue(plan), plan.dropped

    def plan(self, spec_ids, mols: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
             mol_hash: np.ndarray | None = None, target_hash: np.ndarray | None = None,
             drop: np.ndarray | None = None, formulas: np.ndarray | None = None,
             pair_mol: np.ndarray | None = None, pair_pos: np.ndarray | None = None,
             cross_only: np.ndarray | None = None, fallback_key=None) -> BatchPlan:
        """`collate`'s host half: numpy only, no device call."""
        sh, side = self.shape, self.side
        up = BatchPlan([], [])
        S, R, L, M = sh.spectra, sh.rows, sh.row_len, sh.mols
        spec_ids = np.asarray(spec_ids, np.int64)
        n = len(spec_ids)
        assert n <= S
        host = {}  # whole small fields, built here
        p = side.row[spec_ids]
        if (p < 0).any():
            raise KeyError(f"spectrum {spec_ids[np.argmax(p < 0)]} is not in the spectrum part")
        count = np.diff(side.peak_off)[p] if n else np.zeros(0, np.int64)
        j = np.arange(sh.peaks)
        keep = j[None, :] < count[:, None]
        if drop is not None:
            keep &= ~np.asarray(drop[:, : sh.peaks], bool) | (j[None, :] == side.base[p][:, None])
        sizes = 1 + keep.sum(1)
        assert (sizes <= L).all(), "row_len must hold a spectrum with max_peaks peaks"
        row, off = pack_first_fit(sizes.astype(np.int64), L, R)
        valid = row >= 0
        start = row * L + off  # each spectrum's condition token
        kk, jj = np.nonzero(keep & valid[:, None])
        first = np.r_[0, np.cumsum(sizes - 1)][:-1]
        first_valid = np.zeros(n, np.int64)
        first_valid[valid] = np.r_[0, np.cumsum((sizes - 1)[valid])][:-1]
        t = np.arange(len(kk)) - first_valid[kk]
        tok_dest = start[kk] + 1 + t
        tok_src = side.peak_off[p[kk]] + jj
        tok_spec = np.full(R * L, -1, np.int16)
        tok_cond = np.zeros(R * L, bool)
        tok_spec[start[valid]] = np.flatnonzero(valid)
        tok_spec[tok_dest] = kk
        tok_cond[start[valid]] = True
        host["tok_spec"], host["tok_cond"] = tok_spec, tok_cond
        pad = lambda a, dtype, shape=(): np.concatenate([np.asarray(a, dtype), np.zeros((S - n, *shape), dtype)])  # noqa: E731
        host["spec_tok"] = pad(np.where(valid, start, 0), np.int32)
        host["spec_valid"] = pad(valid, np.bool_)
        sp = self.spectra
        host["precursor_mz"] = pad(sp.precursor_mz[spec_ids], np.float64)
        host["adduct_id"] = pad(sp.adduct_id[spec_ids], np.int32)
        host["domain_id"] = pad(sp.domain_id[spec_ids], np.int32)
        host["lib_id"] = pad(sp.lib_id[spec_ids], np.int32)
        host["ce"] = pad(sp.ce[spec_ids], np.float32, (sh.ce_values,))
        host["target_hash"] = pad(target_hash if target_hash is not None else np.zeros(n), np.int64)
        del first

        # Cross-head queries: the condition token, then the cross_peaks most intense packed peaks in m/z order.
        Lq = 1 + sh.cross_peaks
        if sh.cross_peaks:
            x_tok = np.zeros((S, Lq), np.int32)
            x_len = np.ones(S, np.int16)
            q_peak = np.full((S, Lq), -1, np.int64)  # each query's peak (index into the part's peaks)
            ks = np.flatnonzero(valid)
            for k in ks.tolist():
                kept = jj[first_valid[k] : first_valid[k] + sizes[k] - 1] if drop is not None else None
                if kept is None:
                    top = np.asarray(side.q_idx[side.q_off[p[k]] : side.q_off[p[k] + 1]], np.int64)
                    peaks = top
                else:
                    o = side.peak_off[p[k]]
                    inten = np.asarray(side.part.inten[o + kept])
                    top = cross_top(inten, sh.cross_peaks)
                    peaks = kept[top]
                q = len(top)
                x_tok[k, 0] = start[k]
                x_tok[k, 1 : 1 + q] = start[k] + 1 + top
                x_tok[k, 1 + q :] = start[k]
                x_len[k] = 1 + q
                q_peak[k, 1 : 1 + q] = side.peak_off[p[k]] + peaks
            host["x_tok"], host["x_len"] = x_tok, x_len
            annotate = formulas is not None
            deltas = np.full((S, 2), np.nan)
            if annotate:
                formulas = np.asarray(formulas, np.int16)
                assert formulas.shape == (n, sh.slots_per_spectrum, N_ELEMENTS)
                for k in ks.tolist():
                    a = int(sp.adduct_id[spec_ids[k]])
                    assert a >= 0, "spectra of unknown adducts cannot be annotated"
                    deltas[k] = ion_deltas(int(self.charge[a]), float(self.carrier[a]))
            n_query = np.where(np.isnan(deltas[:, 0]), 0, x_len).astype(np.int32)
            ann_idx = np.full((S, Lq), side.zero, np.int64)
            if annotate:
                ann_idx[ks, 0] = side.prec_base + p[ks]
                has = q_peak >= 0
                ann_idx[has] = q_peak[has]
                fallback = self._fallback(spec_ids, p, ks, formulas, q_peak, deltas, fallback_key)
        # Molecules, in `MoleculeData.batch`'s order (stably by source).
        dropped = 0
        if mols is not None:
            src, rows, slots = (np.asarray(a, np.int64) for a in mols)
            order = np.argsort(src, kind="stable")
            src, rows, slots = src[order], rows[order], slots[order]
            hashes = None if mol_hash is None else np.asarray(mol_hash, np.int64)[order]
            store = self.mols
            uid = store.ids(src, rows)
            nm = up.mols = len(uid)
            frag = sh.fragment_cuts and sh.cross_peaks
            # Each molecule's first entry of the values the device reads: in the device store or, on the host, in
            # the batch's own gathered values, uploaded with the plan.
            if store.on_host:
                values, at = store.gather(uid, graphs=bool(sh.graph_rows or frag), fragments=bool(frag))
                for name, a in values.items():
                    up.add("mol:" + name, a)
                fp_at, g_at, f_at, h_at = at["fp"], at.get("g"), at.get("f"), at.get("h")
            else:
                fp_at, g_at = store.fp_off[uid], store.g_off[uid]
                f_at, h_at = (store.f_off[uid], store.f_hi_off[uid]) if frag else (None, None)
            fp_len = store.fp_off[uid + 1] - store.fp_off[uid]
            entries = up.entries = int(fp_len.sum())
            assert (slots < M - 1).all() and entries <= sh.entries, "molecules exceed the batch shape"
            mol_valid = np.zeros(M, bool)
            mol_valid[slots] = True
            mh = np.zeros(M, np.int64)
            if hashes is not None:
                mh[slots] = hashes
            host["mol_hash"] = mh
            out_start = np.r_[0, np.cumsum(fp_len)][:-1]
            up.add("fp_len", fp_len)
            up.add("fp_shift", fp_at - out_start)
            up.add("mol_slot", slots)
            if sh.graph_rows:
                GR, GL = sh.graph_rows, sh.graph_row_len
                B = BONDS_PER_TOKEN * GL
                atoms = self.mols.atoms[uid]
                grow, gstart = pack_first_fit(1 + atoms, GL, GR)
                fit = grow >= 0
                fi = np.flatnonzero(fit)
                m = self.mols.bonds[uid[fi]]
                r = grow[fi]
                by_row = np.argsort(r, kind="stable")
                csum = np.cumsum(m[by_row])
                row_first = np.r_[True, r[by_row][1:] != r[by_row][:-1]]
                group_start = np.maximum.accumulate(np.where(row_first, np.arange(len(fi)), 0))
                used_before = np.zeros(len(fi), np.int64)
                used_before[by_row] = csum - m[by_row] - (csum - m[by_row])[group_start]
                over = used_before + m > B
                if over.any():
                    bad = fi[np.flatnonzero(over)[0]]
                    raise ValueError(f"store row {rows[bad]}: a token row's bonds exceed {B} slots")
                base = grow[fi] * GL + gstart[fi]
                mol_valid[slots[~fit]] = False
                dropped = int((~fit).sum())
                g_len = np.ones(M, np.int16)
                g_len[slots[fi]] = 1 + atoms[fi]
                g_mol_tok = np.zeros(M, np.int32)
                g_mol_tok[slots[fi]] = base
                host["g_len"], host["g_mol_tok"] = g_len, g_mol_tok
                up.add("g_base", base)
                up.add("g_slot", slots[fi])
                up.add("g_atoms", atoms[fi])
                up.add("g_bonds", m)
                up.add("g_bond_at", grow[fi] * B + used_before)
                up.add("g_offset", gstart[fi])
                up.add("g_rec", g_at[fi])
                up.graphs, up.graph_atoms, up.graph_bonds = len(fi), int(atoms[fi].sum()), int(m.sum())
            host["mol_valid"] = mol_valid
            if frag:
                f_len = store.f_off[uid + 1] - store.f_off[uid]
                b_off = np.r_[0, np.cumsum(f_len)][:-1]
                C = sh.slots_per_spectrum
                if pair_mol is None and not sh.pairs:
                    pair, pmol = slots, np.arange(nm)
                else:
                    pm = pair_mol
                    if pm is None:  # each spectrum's own consecutive slots
                        pm = np.full((n, C), -1, np.int64)
                        pm.reshape(-1)[slots] = slots
                    position = np.full(M, -1, np.int64)
                    position[slots] = np.arange(nm)
                    pair = np.flatnonzero(pm.reshape(-1) >= 0)
                    pmol = position[pm.reshape(-1)[pair]]
                    keep_pair = pmol >= 0
                    pair, pmol = pair[keep_pair], pmol[keep_pair]
                up.add("f_len", f_len)
                up.add("f_shift", f_at - b_off)
                up.add("f_hi", h_at)
                up.add("f_src", f_at)
                up.add("f_start", b_off)
                up.add("f_rec", g_at)
                up.add("f_atoms", store.atoms[uid])
                up.add("pair_dest", pair)
                up.add("pair_mol", pmol)
                up.add("pair_spec", pair // C)
                up.fragments, up.fragment_atoms, up.pairs = int(f_len.sum()), int(store.atoms[uid].sum()), len(pair)
        else:
            src = None
            host["mol_valid"] = np.zeros(M, bool)
            host["mol_hash"] = np.zeros(M, np.int64)
        if cross_only is not None:
            assert sh.cross_only, "cross-only negatives need a shape with `cross_only`"
            co = np.zeros(M, bool)
            co[cross_only] = True
            host["mol_cross_only"] = co
        if sh.pairs:
            C = sh.pairs
            pm = pair_mol
            if pm is None:
                pm = np.full((n, C), -1, np.int64)
                if mols is not None:
                    pm.reshape(-1)[slots] = slots
            assert pm.shape == (n, C) and (pm < M - 1).all()
            full = np.full((S, C), M - 1, np.int16)
            full[:n] = np.where(pm >= 0, pm, M - 1)
            host["pair_mol"] = full
            if pair_pos is not None:
                host["pair_pos"] = pad(pair_pos, np.int16)
        if "mol_formula" in self.layout:
            if formulas is None or formulas.shape != (n, sh.slots_per_spectrum, N_ELEMENTS):
                raise ValueError("enabled formula metadata needs exact (spectra, slots, elements) counts")
            mf = np.zeros((M, N_ELEMENTS), np.int16)
            mf[: n * sh.slots_per_spectrum] = formulas.reshape(-1, N_ELEMENTS)
            host["mol_formula"] = mf

        # Spectrum values: indices for the device to gather, or the values themselves from host memory.
        if side.on_host:
            up.add("tok_mz_val", side.part.mz[tok_src])
            up.add("tok_int_val", side.part.inten[tok_src])
        else:
            up.add("tok_src", tok_src)
        up.add("tok_dest", tok_dest)
        if sh.cross_peaks:
            if side.on_host:
                q_mz = np.where(q_peak >= 0, side.part.mz[np.maximum(q_peak, 0)], 0.0)
                q_mz[:n, 0] = sp.precursor_mz[spec_ids]
                up.add("query_mz", q_mz)
                if annotate:
                    up.add("ann_rec", side.ann_rows(ann_idx))
            else:
                prec = np.zeros(S)
                prec[:n] = sp.precursor_mz[spec_ids]
                up.add("q_peak", q_peak)
                up.add("prec_mz", prec)
                if annotate:
                    up.add("ann_idx", ann_idx)
            up.add("n_query", n_query)
            up.add("deltas", deltas)
            if annotate:
                fs = np.zeros((S, sh.slots_per_spectrum, N_ELEMENTS), np.int16)
                fs[:n] = formulas
                up.add("formula", fs)
                if fallback is not None:
                    pairs_fb, block, recs = fallback
                    up.add("fb_pair", pairs_fb)
                    up.add("fb_block", block)
                    up.add("fb_rec", recs)
        for name, a in host.items():
            up.add("host:" + name, a)
        up.host = list(host)
        up.tokens = len(tok_dest)
        up.annotate = bool(sh.cross_peaks) and formulas is not None
        up.fallback = up.annotate and fallback is not None
        up.dropped = dropped
        return up

    def issue(self, plan: BatchPlan) -> DeviceBatch:
        """`collate`'s device half: `plan` uploaded and the batch gathered into the next ring buffer, on the
        collation stream."""
        sh = self.shape
        slot = self.k % len(self.ring)
        self.k += 1
        stream = self.stream
        with torch.cuda.stream(stream) if stream is not None else _null():
            if self.free[slot] is not None:
                stream.wait_event(self.free[slot])
            d = self.upload.send(plan.items, stream) if stream is not None else _send_cpu(plan.items)
            if self.k % RELEASE_EVERY == 0 and (self.side.on_host or (self.mols is not None and self.mols.on_host)):
                from casmi.cache import release_random

                release_random()  # the maps' pages this process read for past batches, unmapped (page cache kept)
            out = self.ring[slot]
            out.copy_(self.template)
            v = self._views(out)
            for name in plan.host:
                v[name].view(-1).copy_(d["host:" + name].view(-1))
            self._spectra(v, d, plan.tokens)
            if plan.annotate:
                self._annotations(v, d, plan.fallback)
            if plan.mols >= 0:
                store = self._store(d)
                self._fingerprints(v, d, store, plan.mols, plan.entries)
                if sh.graph_rows:
                    self._graphs(v, d, store, plan.graphs, plan.graph_atoms, plan.graph_bonds)
                if sh.fragment_cuts and sh.cross_peaks:
                    self._fragments(v, d, store, plan.mols, plan.fragments, plan.fragment_atoms, plan.pairs)
            ready = None
            if stream is not None:
                ready = torch.cuda.Event()
                ready.record(stream)
                self.free[slot] = torch.cuda.Event()
        return DeviceBatch(out, ready, self.free[slot])

    def _views(self, buf: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.shape.views(buf)

    def _store(self, d) -> dict[str, torch.Tensor | None]:
        """The molecule values the device stages gather from: the device store's, or the batch's uploaded ones."""
        if not self.mols.on_host:
            return self.mols.dev
        return {k: d.get("mol:" + k) for k in MoleculeStore.VALUES}

    def _fallback(self, spec_ids, p, ks, formulas, q_peak, deltas, key):
        """Annotations of the (spectrum, slot) pairs whose formula is not their spectrum's structure's, one per
        (spectrum, formula): (pairs, their block, the blocks' records (blocks, Lq, ANN_BYTES)); None if none."""
        if key is not None and key in self.fallback_cache:
            return self.fallback_cache[key]
        from casmi.inverse.store import _ann_compact

        side, sh = self.side, self.shape
        C, Lq = sh.slots_per_spectrum, 1 + sh.cross_peaks
        own = side.formula[p]  # (n, E)
        differ = (formulas != own[:, None]).any(-1)
        valid = np.zeros(len(spec_ids), bool)
        valid[ks] = True
        differ &= valid[:, None]
        result = None
        if differ.any():
            pairs, blocks, recs = [], [], []
            for k in np.flatnonzero(differ.any(1)).tolist():
                cs = np.flatnonzero(differ[k])
                uniq, inv = np.unique(formulas[k, cs].astype(np.int64), axis=0, return_inverse=True)
                qp = q_peak[k][q_peak[k] >= 0]
                mz = np.asarray(side.part.mz[qp], np.float64)
                prec = float(self.spectra.precursor_mz[spec_ids[k]])
                for u, formula in enumerate(uniq):
                    ann = np.zeros((1 + len(mz), N_ANN), np.int16)
                    annotate_spectrum(formula, prec, mz, deltas[k], ann)
                    rec = np.zeros((Lq, ANN_BYTES), np.uint8)
                    rec[: 1 + len(mz)] = _ann_compact(ann)
                    recs.append(rec)
                    sel = cs[inv.ravel() == u]
                    pairs.append(k * C + sel)
                    blocks.append(np.full(len(sel), len(recs) - 1))
            result = (np.concatenate(pairs), np.concatenate(blocks), np.stack(recs))
        if key is not None:
            self.fallback_cache[key] = result
        return result

    # ------------------------------------------------------------------------------------- device stages

    def _spectra(self, v, d, T: int) -> None:
        if not T:
            return
        dest = d["tok_dest"]
        if self.side.on_host:
            mz, inten = d["tok_mz_val"], d["tok_int_val"]
        else:
            src = d["tok_src"]
            mz, inten = self.side.mz[src], self.side.inten[src]
        v["tok_mz"].view(-1)[dest] = mz
        v["tok_int"].view(-1)[dest] = inten

    def _query_mz(self, d) -> torch.Tensor:
        if self.side.on_host:
            return d["query_mz"]
        q = d["q_peak"]
        mz = self.side.mz[q.clamp(min=0)]
        mz = torch.where(q >= 0, mz, 0.0)
        mz[:, 0] = d["prec_mz"]
        return mz

    def _annotations(self, v, d, fallback) -> None:
        E = N_ELEMENTS
        rec = d["ann_rec"] if self.side.on_host else self.side.ann[d["ann_idx"]]  # (S, Lq, ANN_BYTES)
        out = v["x_ann"]
        _expand(rec[:, None], d["formula"][:, :, None], out)
        if fallback:
            flat = out.view(-1, out.shape[2], out.shape[3])
            recs = d["fb_rec"][d["fb_block"]]  # (pairs, Lq, ANN_BYTES)
            formula = d["formula"].view(-1, E)[d["fb_pair"]][:, None]
            part = torch.empty((len(recs), out.shape[2], out.shape[3]), dtype=out.dtype, device=out.device)
            _expand(recs, formula, part)
            flat[d["fb_pair"]] = part

    def _fingerprints(self, v, d, store, nm: int, entries: int) -> None:
        if not entries:
            return
        dev = self.device
        mol = torch.repeat_interleave(torch.arange(nm, device=dev), d["fp_len"], output_size=entries)
        src = torch.arange(entries, device=dev) + d["fp_shift"][mol]
        v["fp_idx"][:entries] = store["fp_idx"][src]
        v["fp_val"][:entries] = store["fp_val"][src]
        v["fp_row"][:entries] = d["mol_slot"][mol].to(torch.int16)

    def _graphs(self, v, d, store, nf: int, n_atoms: int, n_bonds: int) -> None:
        if not nf:
            return
        dev, data = self.device, store["g_data"]
        sh = self.shape
        base, slot, atoms = d["g_base"], d["g_slot"], d["g_atoms"]
        v["g_kind"][base] = 1
        v["g_mol"][base] = slot.to(torch.int16)
        t = torch.arange(v["g_tok"].shape[1], device=dev)
        v["g_tok"][slot] = (base[:, None] + torch.where(t[None, :] <= atoms[:, None], t[None, :], 0)).to(torch.int32)
        if n_atoms:
            mol = torch.repeat_interleave(torch.arange(nf, device=dev), atoms, output_size=n_atoms)
            first = torch.cumsum(atoms, 0) - atoms
            a = torch.arange(n_atoms, device=dev) - first[mol]
            tok = base[mol] + 1 + a
            v["g_kind"][tok] = 2
            v["g_mol"][tok] = slot[mol].to(torch.int16)
            at = d["g_rec"][mol] + HEADER + a * N_ATOM_FEAT
            v["g_feat"][tok] = data[at[:, None] + torch.arange(N_ATOM_FEAT, device=dev)]
        if n_bonds:
            bonds = d["g_bonds"]
            mol = torch.repeat_interleave(torch.arange(nf, device=dev), bonds, output_size=n_bonds)
            first = torch.cumsum(bonds, 0) - bonds
            b = torch.arange(n_bonds, device=dev) - first[mol]
            bd = d["g_rec"][mol] + HEADER + atoms[mol] * N_ATOM_FEAT
            o = (d["g_offset"][mol] + 1).to(torch.uint8)
            dest = d["g_bond_at"][mol] + b
            pos = v["g_bond_pos"].view(-1, 2)
            pos[dest, 0] = o + data[bd + 2 * b]
            pos[dest, 1] = o + data[bd + 2 * b + 1]
            v["g_bond"].view(-1)[dest] = data[bd + 2 * bonds[mol] + b * N_BOND_FEAT]
        del sh

    def _fragments(self, v, d, store, nm: int, n_frags: int, n_atoms: int, n_pairs: int) -> None:
        from casmi.inverse.fragments import M_H
        from casmi.kernels.fragment_match import fragment_masses, match_fragments

        if not n_frags or not n_pairs:
            return
        dev, data = self.device, store["g_data"]
        atoms = d["f_atoms"]
        # Atom masses as the host computes them: element mass + hydrogens * M_H, two roundings.
        atom_mass = torch.zeros((nm, MAX_ATOMS), dtype=torch.float64, device=dev)
        if n_atoms:
            mol = torch.repeat_interleave(torch.arange(nm, device=dev), atoms, output_size=n_atoms)
            a = torch.arange(n_atoms, device=dev) - (torch.cumsum(atoms, 0) - atoms)[mol]
            at = d["f_rec"][mol] + HEADER + a * N_ATOM_FEAT
            hs = data[at + F_HS].double() * M_H
            atom_mass[mol, a] = self.element_mass[data[at + F_ELEMENT].long()] + hs
        mol = torch.repeat_interleave(torch.arange(nm, device=dev), d["f_len"], output_size=n_frags)
        local = torch.arange(n_frags, device=dev) - d["f_start"][mol]
        frag_src = d["f_src"][mol] + local
        hi = d["f_hi"][mol]
        frag_hi = torch.where(hi >= 0, hi + local, -1)
        masses = fragment_masses(store["f_lo"], store["f_hi"], frag_src, frag_hi, mol, atom_mass)
        Lq = 1 + self.shape.cross_peaks
        match_fragments(d["pair_mol"], d["pair_spec"], d["pair_dest"], d["f_start"], d["f_len"], d["f_src"], d["f_hi"],
                        masses, store["f_cuts"], store["f_lo"], store["f_hi"], self._query_mz(d).contiguous(),
                        d["n_query"], d["deltas"], self.log1p, v["x_frag"].view(-1, Lq),
                        v["x_fatoms"].view(-1, Lq, MAX_ATOMS), v["x_fstat"].view(-1, Lq, 3), TOL_PPM, TOL_ABS)


def _expand(rec: torch.Tensor, formula: torch.Tensor, out: torch.Tensor) -> None:
    """Compact annotation records (..., ANN_BYTES) against formulas (broadcastable (..., N_ELEMENTS)) into `out`
    (..., N_ANN) int16, as `casmi.inverse.store.ann_expand`."""
    E = N_ELEMENTS
    f = rec[..., :E].to(torch.int16)
    matches = rec[..., E].to(torch.int16)
    matched = matches > 0
    out[..., :E] = f
    out[..., E : 2 * E] = torch.where(matched[..., None], formula - f, 0)
    out[..., 2 * E] = matched.to(torch.int16)
    out[..., 2 * E + 1] = matches
    out[..., 2 * E + 2] = rec[..., E + 1].to(torch.int16)
    out[..., 2 * E + 3] = rec[..., E + 2].to(torch.int16) | (rec[..., E + 3].to(torch.int16) << 8)


class HostCollator:
    """`DeviceCollator`'s interface over the reference `InverseShape.collate`, for molecules without batch stores
    (`mols` has `batch(src, rows, slots)`, as `casmi.inverse.train.MoleculeData`): batches are host tensors."""

    def __init__(self, shape: InverseShape, spectra, mols):
        self.shape, self.spectra, self.mols = shape, spectra, mols

    def sizes(self, spec_ids: np.ndarray, drop: np.ndarray | None = None) -> np.ndarray:
        from casmi.inverse.data import spectrum_sizes

        return spectrum_sizes(self.spectra, np.asarray(spec_ids, np.int64), self.shape.peaks, drop)

    def read_ahead(self, spec_ids, mols=None) -> None:
        """Nothing: the reference collation reads the spectrum store, which is not announced."""

    def collate(self, spec_ids, mols=None, mol_hash=None, target_hash=None, drop=None, formulas=None, pair_mol=None,
                pair_pos=None, cross_only=None, fallback_key=None) -> tuple[torch.Tensor, int]:
        batch = None if mols is None else self.mols.batch(*(np.asarray(a, np.int64) for a in mols))
        return self.shape.collate(self.spectra, [int(s) for s in spec_ids], batch, target_hash=target_hash, drop=drop,
                                  formulas=formulas, pair_mol=pair_mol, pair_pos=pair_pos, cross_only=cross_only)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _send_cpu(items: list[tuple[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """The plan's arrays as tensors on the host (a CPU-device collator: tests)."""
    return {name: torch.from_numpy(a) for name, a in items}
