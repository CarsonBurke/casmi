"""Zero-RDKit hot-path data/cache bridge for SpecWorld (`MolBatch`, `SpecAnalogBatch`, `PhysicsChemistry`).

Packs signed V4 `molstore`/`PackedStore`, `spectra_store`, exact 2-cut fragment tables, cached
canonical WL radius-0..R-1 atom hashes, and leave-self-out top-L library analogs (with training
similarity-radius dropout) directly into `contracts.py` tensors. Strictly blocks sealed H2 paths.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch

from casmi.chem import ELEMENTS, formula_vector, parse_adduct
from casmi.compile_cache import pool_size
from casmi.e2s.kpack import PackedStore
from casmi.forward.data import N_BOND_CODES, shortest_paths
from casmi.forward.reference import wl_hashes
from casmi.molstore import N_ATOM_FEAT, MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.contracts import MolBatch, SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.physics import PhysicsChemistry

N_ELEMENTS = len(ELEMENTS)


def check_unsealed(path: Path) -> Path:
    """Reject both declared and symlink-resolved paths addressing sealed H2 panels."""
    def _check(p: Path) -> None:
        if any(part.lower().startswith("h2_frozen_") for part in p.parts):
            raise ValueError(f"SpecWorld data path cannot address sealed H2 artifact: {p}")

    _check(path)
    resolved = path.resolve()
    _check(resolved)
    return resolved


@dataclass(frozen=True)
class PadCaps:
    """Fixed bucket widths when positive, or power-of-two dynamic padding when zero."""

    atoms: int = 0
    fragments: int = 0
    peaks: int = 0
    analog_peaks: int = 48
    wl_radii: int = 3

    def __post_init__(self) -> None:
        if min(self.atoms, self.fragments, self.peaks, self.analog_peaks) < 0 or self.wl_radii < 1:
            raise ValueError("invalid SpecWorld padding caps")


def _pad_width(name: str, cap: int, observed: int, minimum: int) -> int:
    if cap and observed > cap:
        raise ValueError(f"{name} capacity {cap} cannot hold {observed} physical entries")
    return cap or max(minimum, 1 << max(0, observed - 1).bit_length())


def move_dataclass(obj, device: torch.device | str):
    """Move all tensor fields of a frozen dataclass to `device`."""
    return replace(
        obj,
        **{
            f.name: val.to(device, non_blocking=True)
            for f in fields(obj)
            if torch.is_tensor(val := getattr(obj, f.name))
        },
    )


def _pair_codes_from_bonds(n_atoms: int, bonds: np.ndarray, bond_type: np.ndarray) -> np.ndarray:
    """Compute exact `spd * N_BOND_CODES + bond_code` pair matrix matching `kpack._pair_codes`."""
    if n_atoms == 0:
        return np.zeros((0, 0), dtype=np.int64)
    spd = np.empty((n_atoms, n_atoms), dtype=np.int64)
    shortest_paths(n_atoms, np.ascontiguousarray(bonds, dtype=np.int64).reshape(-1, 2), spd)
    bmat = np.zeros((n_atoms, n_atoms), dtype=np.int64)
    if len(bonds):
        u, v = bonds[:, 0].astype(np.int64), bonds[:, 1].astype(np.int64)
        bt = np.clip(bond_type.astype(np.int64), 1, N_BOND_CODES - 1)
        bmat[u, v] = bt
        bmat[v, u] = bt
    return spd * N_BOND_CODES + bmat


class _MolRecord(NamedTuple):
    atoms: np.ndarray        # (A, F_a) float32/int8
    pair_code: np.ndarray    # (A, A) int64
    wl: np.ndarray           # (A, R) int64
    frag_mask: np.ndarray    # (F, A) bool
    frag_counts: np.ndarray  # (F, E) int16
    frag_mass: np.ndarray    # (F,) float64


class SpecWorldMolCollator:
    """Zero-RDKit hot-path collator over one or more immutable `PackedStore`s (plus optional `MolStore`).

    Reads cached atom features, shortest-path+bond pair codes, exact 2-cut subgraphs/subformulas,
    and LRU-cached canonical WL radius-0..R-1 hashes. Supports unified `{C_DB U C_Gen}` packs.
    """

    def __init__(
        self,
        stores: PackedStore | tuple[PackedStore, ...],
        *,
        wl_radii: int = 3,
        max_cuts: int = 2,
        cache_size: int = 65_536,
    ):
        self.stores = (stores,) if isinstance(stores, PackedStore) else tuple(stores)
        if not self.stores:
            raise ValueError("SpecWorldMolCollator requires at least one PackedStore")
        self.ends = np.cumsum([len(st.atom_off) - 1 for st in self.stores]).tolist()
        self.wl_radii = int(wl_radii)
        self.max_cuts = int(max_cuts)
        self.atom_dim = int(self.stores[0].atom_feat.shape[-1])
        self._get_record = lru_cache(maxsize=cache_size)(self._load_record)

    @property
    def total_molecules(self) -> int:
        return int(self.ends[-1])

    def _locate(self, row: int) -> tuple[PackedStore, int]:
        idx = bisect_right(self.ends, row)
        if idx >= len(self.stores):
            raise IndexError(f"molecule row {row} out of range (total={self.total_molecules})")
        local = row - (self.ends[idx - 1] if idx > 0 else 0)
        return self.stores[idx], local

    def _load_record(self, row: int) -> _MolRecord:
        st, loc = self._locate(row)
        atoms = np.asarray(st.atoms(loc))
        na = len(atoms)
        bonds, bfeat = st.bond_arrays(loc)
        if hasattr(st, "code") and hasattr(st, "code_off"):
            c0, c1 = int(st.code_off[loc]), int(st.code_off[loc + 1])
            pair_code = np.asarray(st.code[c0:c1], dtype=np.int64).reshape(na, na)
        else:
            bt = np.asarray(bfeat[:, 0], dtype=np.int64) if len(bfeat) else np.zeros((0,), dtype=np.int64)
            pair_code = _pair_codes_from_bonds(na, np.asarray(bonds, dtype=np.int64), bt)
        bt_wl = np.asarray(bfeat[:, 0], dtype=np.int64) if len(bfeat) else np.zeros((0,), dtype=np.int64)
        wl = wl_hashes(atoms, np.asarray(bonds, dtype=np.int64), bt_wl, self.wl_radii - 1).view(np.int64)

        lo, hi, cuts, _, formula = st.fragments(loc)
        use = cuts <= self.max_cuts
        f_idx = formula[use]
        counts, masses = st.formula_table(loc)
        if na > 0 and len(f_idx) > 0:
            words = (lo[use], hi[use]) if na > 64 else (lo[use],)
            packed = np.stack(words, axis=-1).astype("<u8", copy=False)
            frag_mask = np.unpackbits(packed.view(np.uint8), axis=-1, bitorder="little")[:, :na].view(bool)
            frag_counts = np.asarray(counts[f_idx], dtype=np.int16)
            frag_mass = np.asarray(masses[f_idx], dtype=np.float64)
        else:
            frag_mask = np.zeros((0, na), dtype=bool)
            frag_counts = np.zeros((0, N_ELEMENTS), dtype=np.int16)
            frag_mass = np.zeros((0,), dtype=np.float64)
        return _MolRecord(atoms, pair_code, wl, frag_mask, frag_counts, frag_mass)

    def collate(
        self,
        rows: np.ndarray,
        formula_id: np.ndarray,
        cand_valid: np.ndarray,
        *,
        source_feat: np.ndarray | None = None,
        caps: PadCaps = PadCaps(),
        include_fragments: bool = True,
    ) -> tuple[MolBatch, torch.Tensor]:
        """Pack `(B, K)` molecule row IDs into `MolBatch` + `frag_counts (B, K, F, E)`."""
        rows = np.asarray(rows, dtype=np.int64)
        formula_id = np.asarray(formula_id, dtype=np.int64)
        cand_valid = np.asarray(cand_valid, dtype=bool)
        b, k = rows.shape

        uniq = np.unique(rows[cand_valid]) if cand_valid.any() else np.zeros((0,), dtype=np.int64)
        recs = {int(r): self._get_record(int(r)) for r in uniq.tolist()}
        max_a = max((len(rec.atoms) for rec in recs.values()), default=0)
        max_f = max((len(rec.frag_mass) for rec in recs.values()), default=0) if include_fragments else 0
        a = _pad_width("atom", caps.atoms, max_a, 8)
        f = _pad_width("fragment", caps.fragments, max_f, 16) if include_fragments else 0

        atom_feat = np.zeros((b, k, a, self.atom_dim), dtype=np.float32)
        atom_mask = np.zeros((b, k, a), dtype=bool)
        bond_type = np.zeros((b, k, a, a), dtype=np.int64)
        wl_arr = np.zeros((b, k, a, self.wl_radii), dtype=np.int64)

        if include_fragments:
            frag_mask = np.zeros((b, k, f, a), dtype=bool)
            frag_mass = np.zeros((b, k, f), dtype=np.float64)
            frag_valid = np.zeros((b, k, f), dtype=bool)
            frag_counts = np.zeros((b, k, f, N_ELEMENTS), dtype=np.int16)
        else:
            frag_mask = frag_mass = frag_valid = None
            frag_counts = np.zeros((b, k, 0, N_ELEMENTS), dtype=np.int16)

        for bi, ki in np.argwhere(cand_valid):
            rec = recs[int(rows[bi, ki])]
            na = len(rec.atoms)
            if na == 0:
                continue
            atom_feat[bi, ki, :na] = rec.atoms
            atom_mask[bi, ki, :na] = True
            bond_type[bi, ki, :na, :na] = rec.pair_code
            wl_arr[bi, ki, :na] = rec.wl
            if include_fragments and len(rec.frag_mass) > 0:
                nf = len(rec.frag_mass)
                frag_mask[bi, ki, :nf, :na] = rec.frag_mask
                frag_mass[bi, ki, :nf] = rec.frag_mass
                frag_valid[bi, ki, :nf] = True
                frag_counts[bi, ki, :nf] = rec.frag_counts

        t = torch.from_numpy
        src_t = t(np.asarray(source_feat, dtype=np.float32)) if source_feat is not None else None
        mol = MolBatch(
            atom_feat=t(atom_feat),
            atom_mask=t(atom_mask),
            bond_type=t(bond_type),
            wl_hash=t(wl_arr),
            cand_valid=t(cand_valid),
            formula_id=t(formula_id),
            frag_mask=t(frag_mask) if include_fragments else None,
            frag_mass=t(frag_mass) if include_fragments else None,
            frag_valid=t(frag_valid) if include_fragments else None,
            source_feat=src_t,
        )
        return mol, t(frag_counts)


def pack_smiles_to_molbatch(
    smiles_nested: list[list[str]],
    formula_ids: np.ndarray,
    *,
    wl_radii: int = 3,
    max_cuts: int = 2,
    workers: int = 4,
    caps: PadCaps = PadCaps(),
    source_feat: np.ndarray | None = None,
) -> tuple[MolBatch, torch.Tensor]:
    """Pack novel generated SMILES (`C_Gen`, `list[list[str]]`) via shared persistent `mol_cache()`.

    Every distinct structure is featurized by RDKit at most once ever; repeats read cached arrays.
    Emits `source_feat = [0, 0, 0]` by default (generated candidate provenance).
    """
    b = len(smiles_nested)
    k = max((len(row) for row in smiles_nested), default=0)
    if b == 0 or k == 0:
        raise ValueError("pack_smiles_to_molbatch requires non-empty batch and candidate dimensions")

    flat_smiles = [s for row in smiles_nested for s in row if s]
    uniq = sorted(set(flat_smiles))
    cache = mol_cache()
    eff_w = pool_size(max(1, int(workers)))
    if uniq:
        mrows = cache.rows(pl.Series(uniq, dtype=pl.String), workers=eff_w, chunk=256)
        store = MolStore(cache)
        smi_to_row = {s: int(r) for s, r in zip(uniq, mrows.tolist(), strict=True) if int(r) >= 0 and store.status[int(r)] != 2}
    else:
        store = MolStore(cache)
        smi_to_row = {}

    recs: dict[int, _MolRecord] = {}
    for r in set(smi_to_row.values()):
        atoms = np.asarray(store.atoms(r))
        na = len(atoms)
        bonds, bfeat = store.bond_arrays(r)
        bt = np.asarray(bfeat[:, 0], dtype=np.int64) if len(bfeat) else np.zeros((0,), dtype=np.int64)
        pair_code = _pair_codes_from_bonds(na, np.asarray(bonds, dtype=np.int64), bt)
        wl = wl_hashes(atoms, np.asarray(bonds, dtype=np.int64), bt, wl_radii - 1).view(np.int64)
        lo, hi, cuts, _, formula = store.fragments(r)
        use = cuts <= max_cuts
        f_idx = formula[use]
        counts, masses = store.formula_table(r)
        if na > 0 and len(f_idx) > 0:
            words = (lo[use], hi[use]) if na > 64 else (lo[use],)
            packed = np.stack(words, axis=-1).astype("<u8", copy=False)
            frag_mask = np.unpackbits(packed.view(np.uint8), axis=-1, bitorder="little")[:, :na].view(bool)
            frag_counts = np.asarray(counts[f_idx], dtype=np.int16)
            frag_mass = np.asarray(masses[f_idx], dtype=np.float64)
        else:
            frag_mask = np.zeros((0, na), dtype=bool)
            frag_counts = np.zeros((0, N_ELEMENTS), dtype=np.int16)
            frag_mass = np.zeros((0,), dtype=np.float64)
        recs[r] = _MolRecord(atoms, pair_code, wl, frag_mask, frag_counts, frag_mass)

    a = _pad_width("atom", caps.atoms, max((len(rc.atoms) for rc in recs.values()), default=0), 8)
    f = _pad_width("fragment", caps.fragments, max((len(rc.frag_mass) for rc in recs.values()), default=0), 16)

    atom_feat = np.zeros((b, k, a, N_ATOM_FEAT), dtype=np.float32)
    atom_mask = np.zeros((b, k, a), dtype=bool)
    bond_type = np.zeros((b, k, a, a), dtype=np.int64)
    wl_arr = np.zeros((b, k, a, wl_radii), dtype=np.int64)
    frag_mask = np.zeros((b, k, f, a), dtype=bool)
    frag_mass = np.zeros((b, k, f), dtype=np.float64)
    frag_valid = np.zeros((b, k, f), dtype=bool)
    frag_counts = np.zeros((b, k, f, N_ELEMENTS), dtype=np.int16)
    cand_valid = np.zeros((b, k), dtype=bool)

    for bi, row_s in enumerate(smiles_nested):
        for ki, s in enumerate(row_s):
            r = smi_to_row.get(s)
            if r is None:
                continue
            rec = recs[r]
            na = len(rec.atoms)
            if na == 0:
                continue
            cand_valid[bi, ki] = True
            atom_feat[bi, ki, :na] = rec.atoms
            atom_mask[bi, ki, :na] = True
            bond_type[bi, ki, :na, :na] = rec.pair_code
            wl_arr[bi, ki, :na] = rec.wl
            nf = len(rec.frag_mass)
            if nf > 0:
                frag_mask[bi, ki, :nf, :na] = rec.frag_mask
                frag_mass[bi, ki, :nf] = rec.frag_mass
                frag_valid[bi, ki, :nf] = True
                frag_counts[bi, ki, :nf] = rec.frag_counts

    fids = np.where(cand_valid, np.asarray(formula_ids, dtype=np.int64), -1)
    src = (
        np.zeros((b, k, 3), dtype=np.float32)
        if source_feat is None
        else np.asarray(source_feat, dtype=np.float32)
    )
    t = torch.from_numpy
    mol = MolBatch(
        atom_feat=t(atom_feat),
        atom_mask=t(atom_mask),
        bond_type=t(bond_type),
        wl_hash=t(wl_arr),
        cand_valid=t(cand_valid),
        formula_id=t(fids),
        frag_mask=t(frag_mask),
        frag_mass=t(frag_mass),
        frag_valid=t(frag_valid),
        source_feat=t(src),
    )
    return mol, t(frag_counts)


def merge_mol_batches(
    left: MolBatch,
    right: MolBatch,
    left_counts: torch.Tensor | None = None,
    right_counts: torch.Tensor | None = None,
) -> tuple[MolBatch, torch.Tensor | None]:
    """Concatenate two `MolBatch`es (e.g. `C_DB` and `C_Gen`) along candidate axis `K`, padding `A` & `F`."""
    b = left.atom_mask.shape[0]
    if right.atom_mask.shape[0] != b:
        raise ValueError("merge_mol_batches requires equal batch sizes")
    a = max(left.atom_mask.shape[2], right.atom_mask.shape[2])

    def _pad_a(x: torch.Tensor, dim: int, val: float | int | bool = 0) -> torch.Tensor:
        diff = a - x.shape[dim]
        if diff == 0:
            return x
        pad = [0] * (2 * x.ndim)
        pos = 2 * (x.ndim - 1 - dim) + 1
        pad[pos] = diff
        return torch.nn.functional.pad(x, pad, value=val)

    def _pad_a2(x: torch.Tensor) -> torch.Tensor:
        return _pad_a(_pad_a(x, 2, 0), 3, 0)

    atom_feat = torch.cat((_pad_a(left.atom_feat, 2), _pad_a(right.atom_feat, 2)), dim=1)
    atom_mask = torch.cat((_pad_a(left.atom_mask, 2, False), _pad_a(right.atom_mask, 2, False)), dim=1)
    bond_type = torch.cat((_pad_a2(left.bond_type), _pad_a2(right.bond_type)), dim=1)
    wl_hash = torch.cat((_pad_a(left.wl_hash, 2), _pad_a(right.wl_hash, 2)), dim=1)
    cand_valid = torch.cat((left.cand_valid, right.cand_valid), dim=1)
    formula_id = torch.cat((left.formula_id, right.formula_id), dim=1)

    if left.source_feat is not None or right.source_feat is not None:
        ls = left.source_feat if left.source_feat is not None else left.atom_feat.new_zeros((b, left.cand_valid.shape[1], 3))
        rs = right.source_feat if right.source_feat is not None else right.atom_feat.new_zeros((b, right.cand_valid.shape[1], 3))
        source_feat = torch.cat((ls, rs), dim=1)
    else:
        source_feat = None

    frag_mask = frag_mass = frag_valid = merged_counts = None
    if left.frag_mask is not None and right.frag_mask is not None:
        f = max(left.frag_mask.shape[2], right.frag_mask.shape[2])

        def _pad_f(x: torch.Tensor, dim: int, val: float | int | bool = 0) -> torch.Tensor:
            diff = f - x.shape[dim]
            if diff == 0:
                return x
            pad = [0] * (2 * x.ndim)
            pad[2 * (x.ndim - 1 - dim) + 1] = diff
            return torch.nn.functional.pad(x, pad, value=val)

        frag_mask = torch.cat((_pad_f(_pad_a(left.frag_mask, 3, False), 2, False),
                               _pad_f(_pad_a(right.frag_mask, 3, False), 2, False)), dim=1)
        if left.frag_mass is not None and right.frag_mass is not None:
            frag_mass = torch.cat((_pad_f(left.frag_mass, 2, 0.0), _pad_f(right.frag_mass, 2, 0.0)), dim=1)
        if left.frag_valid is not None and right.frag_valid is not None:
            frag_valid = torch.cat((_pad_f(left.frag_valid, 2, False), _pad_f(right.frag_valid, 2, False)), dim=1)
        if left_counts is not None and right_counts is not None:
            merged_counts = torch.cat((_pad_f(left_counts, 2, 0), _pad_f(right_counts, 2, 0)), dim=1)

    merged = MolBatch(
        atom_feat=atom_feat,
        atom_mask=atom_mask,
        bond_type=bond_type,
        wl_hash=wl_hash,
        cand_valid=cand_valid,
        formula_id=formula_id,
        frag_mask=frag_mask,
        frag_mass=frag_mass,
        frag_valid=frag_valid,
        source_feat=source_feat,
    )
    return merged, merged_counts


class AnalogIndex:
    """Fast in-memory donor table for leave-self-out top-L spectral analog retrieval with radius dropout."""

    def __init__(
        self,
        donors: pl.DataFrame,
        reference_store: SpectrumStore,
        *,
        id_col: str = "bag_id",
        max_analogs: int = 8,
    ):
        self.ref_store = reference_store
        self.max_analogs = int(max_analogs)
        cols = [id_col, "lib_row", "key", "sim"]
        if "exact_eligible" in donors.columns:
            cols.append("exact_eligible")
        d = donors.select(cols).sort([id_col, "sim", "lib_row"], descending=[False, True, False])
        self._by_id: dict[int, list[tuple[int, str, float, bool]]] = {}
        has_ex = "exact_eligible" in d.columns
        for row in d.iter_rows():
            qid = int(row[0])
            lst = self._by_id.setdefault(qid, [])
            if len(lst) < max_analogs * 2:
                lst.append((int(row[1]), str(row[2]), float(row[3]), bool(row[4]) if has_ex else False))

    def select(
        self,
        query_id: int,
        *,
        exclude_key: str | None = None,
        exclude_scans: set[int] | None = None,
        max_sim: float | None = None,
        drop_all: bool = False,
    ) -> list[tuple[int, float]]:
        """Return up to `max_analogs` `(lib_row, sim)` pairs respecting leave-self-out & radius dropout."""
        if drop_all:
            return []
        entries = self._by_id.get(int(query_id))
        if not entries:
            return []
        out: list[tuple[int, float]] = []
        for lib_row, key, sim, _ex in entries:
            if exclude_key and key == exclude_key:
                continue
            if exclude_scans and lib_row in exclude_scans:
                continue
            if max_sim is not None and sim > max_sim:
                continue
            out.append((lib_row, sim))
            if len(out) >= self.max_analogs:
                break
        return out


class SpecWorldSpecCollator:
    """Zero-RDKit multi-scan spectrum + top-L library analog collator."""

    def __init__(
        self,
        store: SpectrumStore,
        *,
        adduct_vocab: dict[str, int] | None = None,
        max_scans: int = 4,
        max_peaks_per_scan: int = 64,
        max_analogs: int = 8,
        analog_peaks: int = 48,
    ):
        self.store = store
        self.max_scans = int(max_scans)
        self.max_peaks_per_scan = int(max_peaks_per_scan)
        self.max_analogs = int(max_analogs)
        self.analog_peaks = int(analog_peaks)

        if adduct_vocab is None:
            self.adduct_vocab = {name: i for i, name in enumerate(store.adducts.names)}
        else:
            self.adduct_vocab = dict(adduct_vocab)
        self._id_map = np.asarray([self.adduct_vocab.get(name, -1) for name in store.adducts.names], dtype=np.int64)

        parsed = [parse_adduct(name) for name in store.adducts.names]
        deltas = np.zeros((len(parsed), N_ELEMENTS), dtype=np.int16)
        charges = np.zeros(len(parsed), dtype=np.int64)
        for i, item in enumerate(parsed):
            if item is not None and item.n_mol == 1:
                deltas[i] = formula_vector(dict(item.delta))
                charges[i] = int(item.charge)
        self._deltas = deltas
        self._charges = charges

    def collate(
        self,
        scan_lists: list[list[int]],
        *,
        analog_index: AnalogIndex | None = None,
        query_ids: list[int] | None = None,
        exclude_keys: list[str | None] | None = None,
        training: bool = False,
        rng: np.random.Generator | None = None,
        analog_drop_prob: float = 0.15,
        radius_drop_prob: float = 0.35,
        caps: PadCaps = PadCaps(),
    ) -> tuple[SpecAnalogBatch, torch.Tensor, torch.Tensor]:
        """Pack multi-scan queries + optional top-L analogs into `(SpecAnalogBatch, scan_delta, scan_charge)`."""
        raw = self.store
        b = len(scan_lists)
        trimmed = [list(sids)[: self.max_scans] for sids in scan_lists]
        s_width = max(1, max((len(x) for x in trimmed), default=1))

        est_peaks = [
            sum(min(int(raw.peak_off[sid + 1] - raw.peak_off[sid]), self.max_peaks_per_scan) for sid in sids if 0 <= sid < len(raw))
            for sids in trimmed
        ]
        p_width = _pad_width("peak", caps.peaks, max(est_peaks, default=0), 16)

        mz = np.zeros((b, p_width), dtype=np.float64)
        intensity = np.zeros((b, p_width), dtype=np.float32)
        peak_scan_id = np.zeros((b, p_width), dtype=np.int64)
        peak_valid = np.zeros((b, p_width), dtype=bool)

        scan_adduct = np.full((b, s_width), -1, dtype=np.int64)
        scan_ce = np.full((b, s_width, 3), np.nan, dtype=np.float32)
        scan_pmz = np.zeros((b, s_width), dtype=np.float64)
        scan_polarity = np.zeros((b, s_width), dtype=np.int64)
        scan_delta = np.zeros((b, s_width, N_ELEMENTS), dtype=np.int16)
        scan_charge = np.zeros((b, s_width), dtype=np.int64)

        for bi, sids in enumerate(trimmed):
            pos = 0
            for sj, sid in enumerate(sids):
                if not 0 <= sid < len(raw):
                    continue
                mass, inten = raw.peaks(sid)
                good = np.isfinite(mass) & np.isfinite(inten) & (mass > 0) & (inten > 0)
                mass, inten = mass[good], inten[good]
                if len(mass) > self.max_peaks_per_scan:
                    take = np.argpartition(inten, -self.max_peaks_per_scan)[-self.max_peaks_per_scan :]
                    mass, inten = mass[take], inten[take]
                if len(mass) > 1 and (mass[1:] < mass[:-1]).any():
                    ord_m = np.argsort(mass, kind="stable")
                    mass, inten = mass[ord_m], inten[ord_m]
                n_take = min(len(mass), p_width - pos)
                if n_take > 0:
                    w = np.sqrt(inten[:n_take].astype(np.float64))
                    w_sum = float(w.sum())
                    if w_sum > 0:
                        mz[bi, pos : pos + n_take] = mass[:n_take]
                        intensity[bi, pos : pos + n_take] = (w / w_sum).astype(np.float32)
                        peak_scan_id[bi, pos : pos + n_take] = sj
                        peak_valid[bi, pos : pos + n_take] = True
                        pos += n_take
                aid = int(raw.adduct_id[sid])
                if 0 <= aid < len(self._id_map):
                    mapped = int(self._id_map[aid])
                    scan_adduct[bi, sj] = mapped
                    chg = int(self._charges[aid])
                    scan_charge[bi, sj] = chg
                    scan_polarity[bi, sj] = int(np.sign(chg))
                    scan_delta[bi, sj] = self._deltas[aid]
                ce_row = raw.ce[sid]
                n_ce = min(3, len(ce_row)) if np.ndim(ce_row) > 0 else 1
                if np.ndim(ce_row) == 0:
                    scan_ce[bi, sj, 0] = float(ce_row)
                else:
                    scan_ce[bi, sj, :n_ce] = ce_row[:n_ce]
                pmz_v = float(raw.precursor_mz[sid])
                scan_pmz[bi, sj] = pmz_v if np.isfinite(pmz_v) and pmz_v > 0 else 0.0

        an_mz = an_int = an_pmz = an_valid = None
        if analog_index is not None and query_ids is not None:
            l_max = min(self.max_analogs, analog_index.max_analogs)
            pa = caps.analog_peaks if caps.analog_peaks > 0 else self.analog_peaks
            an_mz_a = np.zeros((b, l_max, pa), dtype=np.float32)
            an_int_a = np.zeros((b, l_max, pa), dtype=np.float32)
            an_pmz_a = np.zeros((b, l_max), dtype=np.float32)
            an_val_a = np.zeros((b, l_max), dtype=bool)
            ref = analog_index.ref_store
            for bi, qid in enumerate(query_ids):
                ex_key = exclude_keys[bi] if exclude_keys is not None else None
                ex_scans = set(trimmed[bi]) if ref.path.resolve() == raw.path.resolve() else None
                drop_all = False
                max_sim = None
                if training and rng is not None:
                    u = float(rng.random())
                    if u < analog_drop_prob:
                        drop_all = True
                    elif u < analog_drop_prob + radius_drop_prob:
                        max_sim = float(rng.uniform(0.55, 0.95))
                hits = analog_index.select(
                    qid, exclude_key=ex_key, exclude_scans=ex_scans, max_sim=max_sim, drop_all=drop_all
                )
                for li, (lib_row, _sim) in enumerate(hits[:l_max]):
                    if not 0 <= lib_row < len(ref):
                        continue
                    lm, lv = ref.peaks(lib_row)
                    lg = np.isfinite(lm) & np.isfinite(lv) & (lm > 0) & (lv > 0)
                    lm, lv = lm[lg], lv[lg]
                    if len(lm) == 0:
                        continue
                    if len(lm) > pa:
                        tk = np.argpartition(lv, -pa)[-pa:]
                        lm, lv = lm[tk], lv[tk]
                    lw = np.sqrt(lv.astype(np.float64))
                    lw_sum = float(lw.sum())
                    if lw_sum <= 0:
                        continue
                    n_a = len(lm)
                    an_mz_a[bi, li, :n_a] = lm.astype(np.float32)
                    an_int_a[bi, li, :n_a] = (lw / lw_sum).astype(np.float32)
                    r_pmz = float(ref.precursor_mz[lib_row])
                    an_pmz_a[bi, li] = r_pmz if np.isfinite(r_pmz) and r_pmz > 0 else 0.0
                    an_val_a[bi, li] = an_pmz_a[bi, li] > 0.0
            t = torch.from_numpy
            an_mz, an_int, an_pmz, an_valid = t(an_mz_a), t(an_int_a), t(an_pmz_a), t(an_val_a)

        t = torch.from_numpy
        spec = SpecAnalogBatch(
            peak_mz=t(mz),
            peak_intensity=t(intensity),
            peak_scan_id=t(peak_scan_id),
            peak_valid=t(peak_valid),
            scan_adduct=t(scan_adduct),
            scan_ce=t(scan_ce),
            scan_pmz=t(scan_pmz),
            scan_polarity=t(scan_polarity),
            analog_peak_mz=an_mz,
            analog_peak_int=an_int,
            analog_pmz=an_pmz,
            analog_valid=an_valid,
        )
        return spec, t(scan_delta), t(scan_charge)


class SpecWorldBatch(NamedTuple):
    """Unified training/evaluation batch ready for `SpecWorld` joint forward + SwapGuard loss."""

    mol: MolBatch
    spec: SpecAnalogBatch
    chemistry: PhysicsChemistry
    correct: torch.Tensor               # (B, K) bool
    from_db: torch.Tensor               # (B, K) bool
    truth_idx: torch.Tensor             # (B,) int64
    wrong_spec: SpecAnalogBatch | None = None
    wrong_chemistry: PhysicsChemistry | None = None
    wrong_valid: torch.Tensor | None = None
    true_tanimoto: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> SpecWorldBatch:
        return SpecWorldBatch(
            mol=move_dataclass(self.mol, device),
            spec=move_dataclass(self.spec, device),
            chemistry=move_dataclass(self.chemistry, device),
            correct=self.correct.to(device, non_blocking=True),
            from_db=self.from_db.to(device, non_blocking=True),
            truth_idx=self.truth_idx.to(device, non_blocking=True),
            wrong_spec=move_dataclass(self.wrong_spec, device) if self.wrong_spec is not None else None,
            wrong_chemistry=move_dataclass(self.wrong_chemistry, device) if self.wrong_chemistry is not None else None,
            wrong_valid=self.wrong_valid.to(device, non_blocking=True) if self.wrong_valid is not None else None,
            true_tanimoto=self.true_tanimoto.to(device, non_blocking=True) if self.true_tanimoto is not None else None,
        )


def make_physics_chemistry(
    frag_counts: torch.Tensor,
    spec: SpecAnalogBatch,
    scan_delta: torch.Tensor,
    scan_charge: torch.Tensor,
) -> PhysicsChemistry:
    """Assemble validated `PhysicsChemistry` directly from collator outputs."""
    return PhysicsChemistry(
        frag_counts=frag_counts,
        peak_scan_id=spec.peak_scan_id,
        scan_charge=scan_charge,
        scan_pmz=spec.scan_pmz,
        scan_delta=scan_delta,
    )


class SpecWorldV4Dataset:
    """Signed V4 zero-exposure joint dataset emitting `SpecWorldBatch` with multi-scan + wrong controls."""

    def __init__(
        self,
        *,
        cfg: SpecWorldConfig = SpecWorldConfig(),
        max_scans: int = 3,
        max_peaks_per_scan: int = 64,
        analog_donors_path: Path | None = None,
        seed: int = 2603,
    ):
        from scripts.specworld.physics_data import bag_rows, matched_controls, open_signed_fit

        self._bag_rows = bag_rows
        source = open_signed_fit()
        self.cfg = cfg
        self.seed = int(seed)
        self.binding = dict(source.binding)
        self.mol_collator = SpecWorldMolCollator(PackedStore(source.packed), wl_radii=cfg.wl_radii)
        self.spec_collator = SpecWorldSpecCollator(
            source.raw,
            max_scans=max_scans,
            max_peaks_per_scan=max_peaks_per_scan,
            max_analogs=cfg.max_analogs,
        )
        self.n_adducts = len(self.spec_collator.adduct_vocab)
        self.analog_index: AnalogIndex | None = None
        self._analog_id_mode = "owner"
        if analog_donors_path is not None and check_unsealed(analog_donors_path).is_file():
            donors_df = pl.read_parquet(analog_donors_path)
            if "query_row" in donors_df.columns:
                id_col = "query_row"
                self._analog_id_mode = "scan"
            elif "mol_id" in donors_df.columns:
                id_col = "mol_id"
                self._analog_id_mode = "owner"
            else:
                id_col = "bag_id"
                self._analog_id_mode = "bag"
            self.analog_index = AnalogIndex(donors_df, source.raw, id_col=id_col, max_analogs=cfg.max_analogs)

        members = source.members
        self.owners = members["mol_id"].to_numpy()
        self.groups = members["group"].to_numpy()
        self.formulas = members["formula"].to_numpy()
        self.keys = members["key"].to_numpy()
        self.rows = members["row"].to_numpy()
        self.scan_counts = members["spectra"].list.len().to_numpy().astype(np.int64)
        self.scan_starts = np.r_[0, self.scan_counts.cumsum()[:-1]]
        self.scans = members["spectra"].explode(empty_as_null=False).to_numpy()
        self.scan_member = np.full(len(source.raw), -1, dtype=np.int32)
        self.scan_member[self.scans] = np.repeat(np.arange(len(members), dtype=np.int32), self.scan_counts)
        self.wrong_scan = matched_controls(
            source.pairs, self.scan_member, self.owners, self.keys, self.formulas, source.raw
        )

        off = self.mol_collator.stores[0].atom_off
        rival_rows = source.candidates["row"].to_numpy()
        avail = (rival_rows >= 0) & (rival_rows < len(off) - 1) & (off[rival_rows + 1] > off[rival_rows])
        sorted_rivals = source.candidates.filter(avail).sort(
            ["near_proxy", "measured", "row"], descending=[True, True, False], maintain_order=True
        )
        self.candidates: dict[tuple, list[tuple[int, str]]] = {}
        self.nearest: dict[tuple, list[tuple[int, str]]] = {}
        for grp, form, row, key, near in sorted_rivals.select("group", "formula", "row", "key", "near").iter_rows():
            self.candidates.setdefault((grp, form), []).append((int(row), str(key)))
            if near >= 0:
                self.nearest.setdefault((grp, form, int(near)), []).append((int(row), str(key)))

    def _owner_scans(self, primary_sid: int) -> list[int]:
        owner = int(self.scan_member[primary_sid])
        if owner < 0:
            return [int(primary_sid)]
        start, count = int(self.scan_starts[owner]), int(self.scan_counts[owner])
        others = self.scans[start : start + count]
        return [int(primary_sid), *[int(x) for x in others if int(x) != int(primary_sid)][: self.spec_collator.max_scans - 1]]

    def batches(
        self,
        batch_size: int,
        rivals: int,
        steps: int,
        *,
        caps: PadCaps = PadCaps(),
        training: bool = True,
    ):
        """Yield deterministic `SpecWorldBatch`es with multi-scan views, WL hashes, 2-cut frags, & wrong controls."""
        rng = np.random.default_rng(self.seed)
        offsets = rng.integers(self.scan_counts)
        emitted = 0
        while emitted < steps:
            primary_scans = self.scans[self.scan_starts + offsets]
            offsets = (offsets + 1) % self.scan_counts
            order = rng.permutation(len(self.rows))
            for left in range(0, len(order) - batch_size + 1, batch_size):
                ix = order[left : left + batch_size]
                yield self._make_batch(ix, primary_scans[ix], rivals, caps, training=training, rng=rng)
                emitted += 1
                if emitted == steps:
                    return

    def _make_batch(
        self,
        indices: np.ndarray,
        primary_scans: np.ndarray,
        rivals: int,
        caps: PadCaps,
        *,
        training: bool,
        rng: np.random.Generator,
    ) -> SpecWorldBatch:
        b = len(indices)
        k = rivals + 1
        rows = np.zeros((b, k), dtype=np.int64)
        valid = np.zeros((b, k), dtype=bool)
        correct = np.zeros((b, k), dtype=bool)
        from_db = np.zeros((b, k), dtype=bool)
        wrong_valid = np.zeros((b, k), dtype=bool)

        wrong_prim = self.wrong_scan[primary_scans]
        donors = self.scan_member[wrong_prim.clip(min=0)]
        for i, idx in enumerate(indices.tolist()):
            grp = (self.groups[idx], self.formulas[idx])
            pref = self.nearest.get((*grp, int(self.owners[idx])), ())
            sel = self._bag_rows(int(self.rows[idx]), str(self.keys[idx]), pref, self.candidates.get(grp, ()), rivals)
            n = len(sel)
            rows[i, :n] = list(sel.values())
            valid[i, :n] = True
            correct[i, 0] = True
            from_db[i, :n] = True
            if wrong_prim[i] >= 0:
                wrong_valid[i, :n] = np.asarray(list(sel.keys())) != str(self.keys[donors[i]])

        formula_id = np.where(valid, 0, -1).astype(np.int64)
        source_feat = np.zeros((b, k, 3), dtype=np.float32)
        source_feat[valid, 0] = 1.0  # is_db=1 for V4 catalogue candidates
        mol, frag_counts = self.mol_collator.collate(rows, formula_id, valid, source_feat=source_feat, caps=caps)

        real_views = [self._owner_scans(int(s)) for s in primary_scans.tolist()]
        wrong_sids = np.where(wrong_prim >= 0, wrong_prim, primary_scans)
        wrong_views = [self._owner_scans(int(s)) for s in wrong_sids.tolist()]

        q_ids = (
            [int(s) for s in primary_scans.tolist()]
            if self._analog_id_mode == "scan"
            else [int(self.owners[idx]) for idx in indices.tolist()]
        )
        ex_keys = [str(self.keys[idx]) for idx in indices.tolist()]
        spec, s_delta, s_charge = self.spec_collator.collate(
            real_views,
            analog_index=self.analog_index,
            query_ids=q_ids,
            exclude_keys=ex_keys,
            training=training,
            rng=rng,
            caps=caps,
        )
        w_spec, w_delta, w_charge = self.spec_collator.collate(
            wrong_views,
            analog_index=None,
            training=False,
            caps=caps,
        )
        chem = make_physics_chemistry(frag_counts, spec, s_delta, s_charge)
        w_chem = make_physics_chemistry(frag_counts, w_spec, w_delta, w_charge)
        return SpecWorldBatch(
            mol=mol,
            spec=spec,
            chemistry=chem,
            correct=torch.from_numpy(correct),
            from_db=torch.from_numpy(from_db),
            truth_idx=torch.zeros(b, dtype=torch.long),
            wrong_spec=w_spec,
            wrong_chemistry=w_chem,
            wrong_valid=torch.from_numpy(wrong_valid),
        )
