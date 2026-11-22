"""Inverse-model batches assembled on the GPU from the compact stores of `casmi.inverse.store`.

`DeviceCollator.collate` writes the batch `casmi.inverse.data.InverseShape.collate` writes, byte for byte, into a
device buffer. The host plans the batch, which is small, sequential work: which spectra and molecules, the first-fit
packing of spectra and graphs into their token rows, the cross head's queries, and an index for every value. The
device moves the data: peaks, fingerprints, graph records and fragments are gathered from the stores held on it, and
the fragment evidence is computed there (`casmi.kernels.fragment_match`). One host-to-device copy carries the plan; no
step waits on the device. With `spectra_on_host` the spectrum side of the stores stays in page-locked host memory and
the host gathers the batch's few peaks and annotations itself, for when device memory is short.

Annotations come from the spectrum store, where every peak is annotated against its spectrum's structure's formula.
Training slots share that formula (same-formula decoys); a slot of another formula (near-mass or mined decoys, an
evaluation unit's empty slots) is annotated on the host, as the reference collate does, once per (spectrum, formula),
and the result can be cached by the caller (`fallback_key`) where batches repeat (evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from casmi.inverse.annotate import N_ANN, N_ELEMENTS, TOL_ABS, TOL_PPM, annotate_spectrum, ion_deltas
from casmi.inverse.data import InverseShape, cross_top, empty_batch, pack_first_fit
from casmi.inverse.store import ANN_BYTES, MoleculePart, SpectrumPart
from casmi.molgraph import BONDS_PER_TOKEN, HEADER, MAX_ATOMS
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT

F_ELEMENT, F_HS = 0, 2  # atom feature columns of a graph record (`casmi.inverse.fragments`)
UPLOAD_CHUNK = 1 << 27  # bytes per host-to-device copy of a store array


def _to_device(a: np.ndarray, device, pin: bool = False) -> torch.Tensor:
    """A (memory-mapped) host array on `device`, copied in chunks so no whole-array host copy is ever made; or, with
    `pin`, into page-locked host memory."""
    a = np.asarray(a)
    pin = pin and torch.cuda.is_available()  # a CPU-only process (tests) keeps it pageable
    out = torch.empty(a.shape, dtype=torch.from_numpy(a[:0]).dtype, device="cpu" if pin else device, pin_memory=pin)
    flat, n = out.view(-1), a.size
    step = max(1, UPLOAD_CHUNK // max(a.itemsize, 1))
    src = a.reshape(-1)
    for i in range(0, n, step):
        flat[i : i + step].copy_(torch.from_numpy(np.ascontiguousarray(src[i : i + step])))
    return out


@dataclass
class DeviceBatch:
    """A collated batch in a device buffer: `ready` when its collation has run; the consumer records `free` once its
    own work reading the buffer is queued (`casmi.cuda_graph.StaticBatch.load`)."""

    buf: torch.Tensor
    ready: torch.cuda.Event | None
    free: torch.cuda.Event | None


class MoleculeStore:
    """Molecule parts of several structure tables, concatenated on a device; on the host, each table row's molecule
    (`uid`, -1: not held) and the lengths the plan needs (fingerprint entries, atoms, bonds, fragments)."""

    def __init__(self, parts: dict[int, MoleculePart], table_rows: dict[int, int], device):
        self.sources = sorted(parts)
        self.uid = {}
        base = 0
        fp_off, g_off, f_off, f_hi_off, bonds, atoms = [], [], [], [], [], []
        dev = {k: [] for k in ("fp_idx", "fp_val", "g_data", "f_lo", "f_cuts", "f_hi")}
        e = g = f = h = 0
        for source in self.sources:
            part = parts[source]
            rows = np.asarray(part.rows)
            uid = np.full(table_rows[source], -1, np.int64)
            uid[rows] = base + np.arange(len(rows))
            self.uid[source] = uid
            base += len(rows)
            fp_off.append(np.asarray(part.fp_off[:-1]) + e)
            g_off.append(np.asarray(part.g_off[:-1]) + g)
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
        self.n = base
        self.fp_off = np.r_[np.concatenate(fp_off), e].astype(np.int64)
        self.g_off = np.concatenate(g_off).astype(np.int64)
        self.atoms = np.concatenate(atoms)
        self.bonds = np.concatenate(bonds)
        self.fragments = bool(f_off)
        if self.fragments:
            assert len(f_off) == len(self.sources), "every molecule part has fragments, or none"
            self.f_off = np.r_[np.concatenate(f_off), f].astype(np.int64)
            self.f_hi_off = np.concatenate(f_hi_off).astype(np.int64)
        self.dev = {k: _to_device(np.concatenate(v) if len(v) > 1 else v[0], device) if v else None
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
        return sum(t.numel() * t.element_size() for t in self.dev.values() if t is not None)


class SpectrumSide:
    """A spectrum part's arrays where the collator reads them: the plan's (offsets, base peaks, queries, formulas) on
    the host, the values (peaks, annotations) on the device or, with `on_host`, in page-locked host memory. The
    annotation table is the peaks', then the precursors', then one empty record."""

    def __init__(self, part: SpectrumPart, n_spectra: int, device, on_host: bool):
        self.part, self.on_host = part, on_host
        self.row = np.full(n_spectra, -1, np.int64)
        self.row[np.asarray(part.spec)] = np.arange(len(part.spec))
        self.peak_off = np.asarray(part.peak_off)
        self.base = np.asarray(part.base, np.int64)
        self.q_off = np.asarray(part.q_off)
        self.formula = np.asarray(part.formula)
        self.n_peaks = int(self.peak_off[-1])
        self.prec_base = self.n_peaks
        self.zero = self.n_peaks + len(part.spec)
        ann = np.concatenate([np.asarray(part.ann), np.asarray(part.ann_prec), np.zeros((1, ANN_BYTES), np.uint8)])
        self.mz = _to_device(part.mz, device, pin=on_host)
        self.inten = _to_device(part.inten, device, pin=on_host)
        self.ann = _to_device(ann, device, pin=on_host)
        del ann
        if on_host:
            self.mz_np, self.inten_np, self.ann_np = self.mz.numpy(), self.inten.numpy(), self.ann.numpy()

    def nbytes(self) -> int:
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
    """Host arrays of one batch packed into a page-locked buffer and moved to the device in one copy. Buffers are
    reused round-robin, each once the copy that last read it has run."""

    def __init__(self, device, slots: int = 3):
        self.device = device
        self.buffers: list[torch.Tensor | None] = [None] * slots
        self.events: list[torch.cuda.Event | None] = [None] * slots
        self.k = 0
        self.items: list[tuple[str, np.ndarray]] = []

    def add(self, name: str, a: np.ndarray) -> None:
        self.items.append((name, np.ascontiguousarray(a)))

    def send(self, stream) -> dict[str, torch.Tensor]:
        offsets, total = [], 0
        for _, a in self.items:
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
        for (_, a), o in zip(self.items, offsets, strict=True):
            host[o : o + a.nbytes] = a.reshape(-1).view(np.uint8)
        with torch.cuda.stream(stream):
            dev = torch.empty(total, dtype=torch.uint8, device=self.device)
            dev.copy_(buf[:total], non_blocking=True)
            event = self.events[slot] = torch.cuda.Event()
            event.record(stream)
        out = {}
        for (name, a), o in zip(self.items, offsets, strict=True):
            out[name] = dev[o : o + a.nbytes].view(torch.from_numpy(a[:0].reshape(-1)).dtype).view(a.shape)
        self.items = []
        return out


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
        self.upload = _Upload(device)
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

    # ------------------------------------------------------------------------------------------------ the plan

    def collate(self, spec_ids, mols: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                mol_hash: np.ndarray | None = None, target_hash: np.ndarray | None = None,
                drop: np.ndarray | None = None, formulas: np.ndarray | None = None,
                pair_mol: np.ndarray | None = None, pair_pos: np.ndarray | None = None,
                cross_only: np.ndarray | None = None, fallback_key=None) -> tuple[DeviceBatch, int]:
        """`InverseShape.collate(spectra, spec_ids, MoleculeData.batch(src, rows, slots), ...)` on the device, for
        `mols` = (src, rows, slots) and `mol_hash` their metric-key hashes (None: left zero); returns the batch and
        how many molecules it left out (beyond the graph rows)."""
        sh, side, up = self.shape, self.side, self.upload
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
                    top = np.asarray(side.part.q_idx[side.q_off[p[k]] : side.q_off[p[k] + 1]], np.int64)
                    peaks = top
                else:
                    o = side.peak_off[p[k]]
                    inten = np.asarray(side.part.inten[o + kept]) if not side.on_host else side.inten_np[o + kept]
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
            uid = self.mols.ids(src, rows)
            nm = len(uid)
            fp_len = self.mols.fp_off[uid + 1] - self.mols.fp_off[uid]
            entries = int(fp_len.sum())
            assert (slots < M - 1).all() and entries <= sh.entries, "molecules exceed the batch shape"
            mol_valid = np.zeros(M, bool)
            mol_valid[slots] = True
            mh = np.zeros(M, np.int64)
            if hashes is not None:
                mh[slots] = hashes
            host["mol_hash"] = mh
            out_start = np.r_[0, np.cumsum(fp_len)][:-1]
            up.add("fp_len", fp_len)
            up.add("fp_shift", self.mols.fp_off[uid] - out_start)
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
                up.add("g_rec", self.mols.g_off[uid[fi]])
                n_atoms_fit, n_bonds_fit = int(atoms[fi].sum()), int(m.sum())
            host["mol_valid"] = mol_valid
            frag = sh.fragment_cuts and sh.cross_peaks
            if frag:
                f_len = self.mols.f_off[uid + 1] - self.mols.f_off[uid]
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
                up.add("f_shift", self.mols.f_off[uid] - b_off)
                up.add("f_hi", self.mols.f_hi_off[uid])
                up.add("f_src", self.mols.f_off[uid])
                up.add("f_start", b_off)
                up.add("f_rec", self.mols.g_off[uid])
                up.add("f_atoms", self.mols.atoms[uid])
                up.add("pair_dest", pair)
                up.add("pair_mol", pmol)
                up.add("pair_spec", pair // C)
                n_frags, n_atoms_all = int(f_len.sum()), int(self.mols.atoms[uid].sum())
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
            up.add("tok_mz_val", side.mz_np[tok_src])
            up.add("tok_int_val", side.inten_np[tok_src])
        else:
            up.add("tok_src", tok_src)
        up.add("tok_dest", tok_dest)
        if sh.cross_peaks:
            if side.on_host:
                q_mz = np.where(q_peak >= 0, side.mz_np[np.maximum(q_peak, 0)], 0.0)
                q_mz[:n, 0] = sp.precursor_mz[spec_ids]
                up.add("query_mz", q_mz)
                if annotate:
                    up.add("ann_rec", side.ann_np[ann_idx])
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

        # ------------------------------------------------------------------------------------- on the device
        slot = self.k % len(self.ring)
        self.k += 1
        stream = self.stream
        with torch.cuda.stream(stream) if stream is not None else _null():
            if self.free[slot] is not None:
                stream.wait_event(self.free[slot])
            d = up.send(stream) if stream is not None else _send_cpu(up)
            out = self.ring[slot]
            out.copy_(self.template)
            v = self._views(out)
            for name in host:
                v[name].view(-1).copy_(d["host:" + name].view(-1))
            self._spectra(v, d, len(tok_dest))
            if sh.cross_peaks and formulas is not None:
                self._annotations(v, d, fallback)
            if mols is not None:
                self._fingerprints(v, d, nm, entries)
                if sh.graph_rows:
                    self._graphs(v, d, len(fi), n_atoms_fit, n_bonds_fit)
                if sh.fragment_cuts and sh.cross_peaks:
                    self._fragments(v, d, nm, n_frags, n_atoms_all, len(pair))
            ready = None
            if stream is not None:
                ready = torch.cuda.Event()
                ready.record(stream)
                self.free[slot] = torch.cuda.Event()
        return DeviceBatch(out, ready, self.free[slot]), dropped

    def _views(self, buf: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.shape.views(buf)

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
            mz_store = side.mz_np if side.on_host else side.part.mz
            for k in np.flatnonzero(differ.any(1)).tolist():
                cs = np.flatnonzero(differ[k])
                uniq, inv = np.unique(formulas[k, cs].astype(np.int64), axis=0, return_inverse=True)
                qp = q_peak[k][q_peak[k] >= 0]
                mz = np.asarray(mz_store[qp], np.float64)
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
        if fallback is not None:
            flat = out.view(-1, out.shape[2], out.shape[3])
            recs = d["fb_rec"][d["fb_block"]]  # (pairs, Lq, ANN_BYTES)
            formula = d["formula"].view(-1, E)[d["fb_pair"]][:, None]
            part = torch.empty((len(recs), out.shape[2], out.shape[3]), dtype=out.dtype, device=out.device)
            _expand(recs, formula, part)
            flat[d["fb_pair"]] = part

    def _fingerprints(self, v, d, nm: int, entries: int) -> None:
        if not entries:
            return
        dev = self.device
        mol = torch.repeat_interleave(torch.arange(nm, device=dev), d["fp_len"], output_size=entries)
        src = torch.arange(entries, device=dev) + d["fp_shift"][mol]
        v["fp_idx"][:entries] = self.mols.dev["fp_idx"][src]
        v["fp_val"][:entries] = self.mols.dev["fp_val"][src]
        v["fp_row"][:entries] = d["mol_slot"][mol].to(torch.int16)

    def _graphs(self, v, d, nf: int, n_atoms: int, n_bonds: int) -> None:
        if not nf:
            return
        dev, data = self.device, self.mols.dev["g_data"]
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

    def _fragments(self, v, d, nm: int, n_frags: int, n_atoms: int, n_pairs: int) -> None:
        from casmi.inverse.fragments import M_H
        from casmi.kernels.fragment_match import fragment_masses, match_fragments

        if not n_frags or not n_pairs:
            return
        dev, data, store = self.device, self.mols.dev["g_data"], self.mols.dev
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


def _send_cpu(up: _Upload) -> dict[str, torch.Tensor]:
    """The plan's arrays as tensors on the host (a CPU-device collator: tests)."""
    out = {name: torch.from_numpy(a) for name, a in up.items}
    up.items = []
    return out
