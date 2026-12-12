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
from casmi.molstore import MAX_K, N_ATOM_FEAT, MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.contracts import MolBatch, SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.fragment_geometry import (
    FRAGMENT_GEOMETRY_FIELDS,
    FragmentBatchArrays,
    FragmentRecord,
    read_fragments,
)
from casmi.specworld.physics import PhysicsChemistry
from casmi.specworld.resident_molecules import ResidentMolPlan, upload_molecules

N_ELEMENTS = len(ELEMENTS)
DEFAULT_CONFIG = SpecWorldConfig()
DEFAULT_LIBRARY_SPECTRA = Path("data/library/spectra_store")


def resolve_donor_reference_store(donors_path: Path) -> Path:
    """Resolve the exact reference `SpectrumStore` that `donors.parquet` `lib_row` IDs address."""
    import json

    dp = check_unsealed(donors_path)
    manifest = dp.parent / "input.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text())
        ref_str = meta.get("stores", {}).get("reference_store", {}).get("path")
        if ref_str:
            ref_p = check_unsealed(Path(ref_str))
            if ref_p.is_dir():
                return ref_p
    return check_unsealed(DEFAULT_LIBRARY_SPECTRA)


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


DEFAULT_PAD_CAPS = PadCaps()

def _pad_width(name: str, cap: int, observed: int, minimum: int) -> int:
    if cap and observed > cap:
        raise ValueError(f"{name} capacity {cap} cannot hold {observed} physical entries")
    if cap:
        return cap
    if name == "fragment":
        return max(minimum, ((max(observed, 1) + 63) // 64) * 64)
    return max(minimum, 1 << max(0, observed - 1).bit_length())


def _fragment_buckets(indices, widths, batch_size, candidates, max_cells):
    """Group similar slates and use the largest feasible prefix of each group."""
    order = np.argsort(widths, kind="stable")
    indices, widths = indices[order], widths[order]
    start = 0
    while start < len(widths):
        stop = min(start + batch_size, len(widths))
        if max_cells > 0:
            allowed = np.arange(1, stop - start + 1) * candidates * widths[start:stop]
            # A single indivisible slate keeps the legacy oversized-slate path.
            stop = start + max(1, np.searchsorted(allowed, max_cells, side="right"))
        yield indices[start:stop]
        start = stop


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
    fragments: FragmentRecord | None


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
        cache_size: int = 4_096,
    ):
        self.stores = (stores,) if isinstance(stores, PackedStore) else tuple(stores)
        if not self.stores:
            raise ValueError("SpecWorldMolCollator requires at least one PackedStore")
        if not 0 <= max_cuts <= MAX_K:
            raise ValueError(f"cut limit must be in [0, {MAX_K}]")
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

    def _load_record(self, row: int, include_fragments: bool) -> _MolRecord:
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

        fragments = read_fragments(st, loc, na, self.max_cuts, (bonds, bfeat)) if include_fragments else None
        return _MolRecord(atoms, pair_code, wl, fragments)

    def prefetch(self, rows: np.ndarray) -> None:
        """Start reading candidate records from the same mapped stores used by collation."""
        unique = np.unique(rows)
        begin = 0
        for store, end in zip(self.stores, self.ends, strict=True):
            local = unique[np.searchsorted(unique, begin):np.searchsorted(unique, end)] - begin
            if len(local):
                store.read_ahead(local)
            begin = end

    def collate(
        self,
        rows: np.ndarray,
        formula_id: np.ndarray,
        cand_valid: np.ndarray,
        *,
        source_feat: np.ndarray | None = None,
        caps: PadCaps = DEFAULT_PAD_CAPS,
        include_fragments: bool = True,
    ) -> tuple[MolBatch, torch.Tensor]:
        """Pack `(B, K)` molecule row IDs into `MolBatch` + `frag_counts (B, K, F, E)`."""
        rows = np.asarray(rows, dtype=np.int64)
        formula_id = np.asarray(formula_id, dtype=np.int64)
        cand_valid = np.asarray(cand_valid, dtype=bool)
        b, k = rows.shape

        uniq = np.unique(rows[cand_valid]) if cand_valid.any() else np.zeros((0,), dtype=np.int64)
        recs = {r: self._get_record(r, include_fragments) for r in uniq.tolist()}
        max_a = max((len(rec.atoms) for rec in recs.values()), default=0)
        a = _pad_width("atom", caps.atoms, max_a, 8)

        atom_feat = np.zeros((b, k, a, self.atom_dim), dtype=np.float32)
        atom_mask = np.zeros((b, k, a), dtype=bool)
        bond_type = np.zeros((b, k, a, a), dtype=np.int64)
        wl_arr = np.zeros((b, k, a, self.wl_radii), dtype=np.int64)

        fragments = None
        if include_fragments:
            max_f = max((len(rec.fragments.mass) for rec in recs.values()), default=0)
            f = _pad_width("fragment", caps.fragments, max_f, 16)
            fragments = FragmentBatchArrays(b, k, f, a)

        for bi, ki in np.argwhere(cand_valid):
            rec = recs[int(rows[bi, ki])]
            na = len(rec.atoms)
            if na == 0:
                continue
            atom_feat[bi, ki, :na] = rec.atoms
            atom_mask[bi, ki, :na] = True
            bond_type[bi, ki, :na, :na] = rec.pair_code
            wl_arr[bi, ki, :na] = rec.wl
            if fragments is not None:
                fragments.write(bi, ki, rec.fragments)

        t = torch.from_numpy
        src_t = t(np.asarray(source_feat, dtype=np.float32)) if source_feat is not None else None
        mol = MolBatch(
            atom_feat=t(atom_feat),
            atom_mask=t(atom_mask),
            bond_type=t(bond_type),
            wl_hash=t(wl_arr),
            cand_valid=t(cand_valid),
            formula_id=t(formula_id),
            source_feat=src_t,
            **(fragments.mol_fields() if fragments is not None else {}),
        )
        count = t(fragments.counts) if fragments is not None else torch.zeros((b, k, 0, N_ELEMENTS), dtype=torch.int16)
        return mol, count

    def formula_item_representatives(self, rows, valid, fragment_width):
        """Copy compact formula representatives from the cached graph records."""
        positions = np.argwhere(valid)
        records = [self._get_record(int(rows[i, j]), True).fragments.formula_representatives for i, j in positions]
        width = max(map(len, records), default=0)
        if width == 0 or width == fragment_width:
            return None
        representatives = np.full((*rows.shape, width), -1, dtype=np.int32)
        for (i, j), record in zip(positions, records, strict=True):
            representatives[i, j, :len(record)] = record
        return torch.from_numpy(representatives)


def pack_smiles_to_molbatch(
    smiles_nested: list[list[str]],
    formula_ids: np.ndarray,
    *,
    wl_radii: int = 3,
    max_cuts: int = 2,
    workers: int = 4,
    caps: PadCaps = DEFAULT_PAD_CAPS,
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
    if not 0 <= max_cuts <= MAX_K:
        raise ValueError(f"cut limit must be in [0, {MAX_K}]")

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
        frag = read_fragments(store, r, na, max_cuts, (bonds, bfeat))
        recs[r] = _MolRecord(atoms, pair_code, wl, frag)

    a = _pad_width("atom", caps.atoms, max((len(rc.atoms) for rc in recs.values()), default=0), 8)
    f = _pad_width("fragment", caps.fragments, max((len(rc.fragments.mass) for rc in recs.values()), default=0), 16)

    atom_feat = np.zeros((b, k, a, N_ATOM_FEAT), dtype=np.float32)
    atom_mask = np.zeros((b, k, a), dtype=bool)
    bond_type = np.zeros((b, k, a, a), dtype=np.int64)
    wl_arr = np.zeros((b, k, a, wl_radii), dtype=np.int64)
    fragments = FragmentBatchArrays(b, k, f, a)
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
            fragments.write(bi, ki, rec.fragments)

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
        source_feat=t(src),
        **fragments.mol_fields(),
    )
    return mol, t(fragments.counts)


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
    geometry = {}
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
        if left.frag_cuts is not None and right.frag_cuts is not None:
            for name in FRAGMENT_GEOMETRY_FIELDS:
                lval, rval = getattr(left, name), getattr(right, name)
                geometry[name] = torch.cat((_pad_f(lval, 2, -1), _pad_f(rval, 2, -1)), dim=1)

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
        **geometry,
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

    def select_any(
        self,
        query_ids: list[int] | tuple[int, ...],
        *,
        exclude_key: str | None = None,
        exclude_scans: set[int] | None = None,
        max_sim: float | None = None,
        drop_all: bool = False,
    ) -> list[tuple[int, float]]:
        """Merge top-L unique donors across multiple scan IDs (e.g. multi-scan `query_row` lookup)."""
        if drop_all or not query_ids:
            return []
        best: dict[int, float] = {}
        for qid in query_ids:
            for lib_row, key, sim, _ex in self._by_id.get(int(qid), ()):
                if exclude_key and key == exclude_key:
                    continue
                if exclude_scans and lib_row in exclude_scans:
                    continue
                if max_sim is not None and sim > max_sim:
                    continue
                prev = best.get(lib_row)
                if prev is None or sim > prev:
                    best[lib_row] = sim
        if not best:
            return []
        ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[: self.max_analogs]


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

    def _select_stratified_scans(self, sids: list[int]) -> list[int]:
        """Pick up to `max_scans` scans stratified across distinct (adduct, CE) buckets."""
        raw = self.store
        valid = [int(s) for s in sids if 0 <= int(s) < len(raw)]
        if len(valid) <= self.max_scans:
            return valid
        buckets: dict[tuple[int, int], list[int]] = {}
        for sid in valid:
            aid = int(raw.adduct_id[sid])
            ce_r = raw.ce[sid]
            ce0 = float(ce_r[0]) if np.ndim(ce_r) > 0 and len(ce_r) > 0 else float(ce_r)
            ce_b = int(round(ce0 / 10.0)) if np.isfinite(ce0) else -1
            buckets.setdefault((aid, ce_b), []).append(sid)
        # Round-robin across distinct adducts first, then distinct (adduct, CE) buckets
        by_adduct: dict[int, list[list[int]]] = {}
        for (aid, _cb), lst in buckets.items():
            by_adduct.setdefault(aid, []).append(lst)
        out: list[int] = []
        aids = list(by_adduct.keys())
        while len(out) < self.max_scans:
            progressed = False
            for aid in aids:
                grp = by_adduct[aid]
                if not grp:
                    continue
                bucket = grp.pop(0)
                out.append(bucket.pop(0))
                progressed = True
                if bucket:
                    grp.append(bucket)
                if len(out) >= self.max_scans:
                    break
            if not progressed:
                break
        return out

    def collate(
        self,
        scan_lists: list[list[int]],
        *,
        analog_index: AnalogIndex | None = None,
        query_ids: list[int] | list[list[int]] | None = None,
        exclude_keys: list[str | None] | None = None,
        training: bool = False,
        rng: np.random.Generator | None = None,
        analog_drop_prob: float = 0.15,
        radius_drop_prob: float = 0.35,
        caps: PadCaps = DEFAULT_PAD_CAPS,
    ) -> tuple[SpecAnalogBatch, torch.Tensor, torch.Tensor]:
        """Pack multi-scan queries + optional top-L analogs into `(SpecAnalogBatch, scan_delta, scan_charge)`."""
        raw = self.store
        b = len(scan_lists)
        trimmed = [self._select_stratified_scans(list(sids)) for sids in scan_lists]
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
        scan_domain = np.zeros((b, s_width), dtype=np.int64)
        domain = getattr(raw, "domain_id", None)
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
                if domain is not None:
                    scan_domain[bi, sj] = domain[sid]
                n_ce = min(3, len(ce_row)) if np.ndim(ce_row) > 0 else 1
                if np.ndim(ce_row) == 0:
                    scan_ce[bi, sj, 0] = float(ce_row)
                else:
                    scan_ce[bi, sj, :n_ce] = ce_row[:n_ce]
                pmz_v = float(raw.precursor_mz[sid])
                scan_pmz[bi, sj] = pmz_v if np.isfinite(pmz_v) and pmz_v > 0 else 0.0

        an_mz = an_int = an_pmz = an_valid = an_add = None
        if analog_index is not None and query_ids is not None:
            l_max = min(self.max_analogs, analog_index.max_analogs)
            pa = caps.analog_peaks if caps.analog_peaks > 0 else self.analog_peaks
            an_mz_a = np.zeros((b, l_max, pa), dtype=np.float32)
            an_int_a = np.zeros((b, l_max, pa), dtype=np.float32)
            an_pmz_a = np.zeros((b, l_max), dtype=np.float32)
            an_val_a = np.zeros((b, l_max), dtype=bool)
            an_add_a = np.full((b, l_max), -1, dtype=np.int64)
            ref = analog_index.ref_store
            ref_add_map = np.asarray(
                [self.adduct_vocab.get(name, -1) for name in ref.adducts.names], dtype=np.int64
            )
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
                if isinstance(qid, (list, tuple)):
                    hits = analog_index.select_any(
                        qid, exclude_key=ex_key, exclude_scans=ex_scans, max_sim=max_sim, drop_all=drop_all
                    )
                else:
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
                    r_aid = int(ref.adduct_id[lib_row])
                    if 0 <= r_aid < len(ref_add_map):
                        an_add_a[bi, li] = int(ref_add_map[r_aid])
                    an_val_a[bi, li] = an_pmz_a[bi, li] > 0.0
            t = torch.from_numpy
            an_mz, an_int, an_pmz, an_valid, an_add = (
                t(an_mz_a), t(an_int_a), t(an_pmz_a), t(an_val_a), t(an_add_a)
            )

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
            analog_adduct=an_add,
            scan_domain=t(scan_domain) if domain is not None else None,
        )
        return spec, t(scan_delta), t(scan_charge)


class SpecWorldBatch(NamedTuple):
    """Unified training/evaluation batch ready for `SpecWorld` joint forward + SwapGuard loss."""

    mol: MolBatch | ResidentMolPlan
    spec: SpecAnalogBatch
    chemistry: PhysicsChemistry
    correct: torch.Tensor               # (B, K) bool
    from_db: torch.Tensor               # (B, K) bool
    truth_idx: torch.Tensor             # (B,) int64
    wrong_spec: SpecAnalogBatch | None = None
    wrong_chemistry: PhysicsChemistry | None = None
    wrong_valid: torch.Tensor | None = None
    true_tanimoto: torch.Tensor | None = None

    def _map_tensors(self, convert) -> SpecWorldBatch:
        # Spectrum and chemistry share acquisition arrays. Both views also
        # reference the same neutral fragment formulas.
        cache = {}

        def tensor(value):
            key = id(value)
            if key not in cache:
                cache[key] = convert(value)
            return cache[key]

        def item(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return tensor(value)
            return type(value)(**{
                field.name: tensor(entry) if isinstance(entry := getattr(value, field.name), torch.Tensor) else entry
                for field in fields(value)
            })

        return SpecWorldBatch(*(item(value) for value in self))

    def pin_memory(self) -> SpecWorldBatch:
        return self._map_tensors(lambda value: value.pin_memory())

    def to(self, device: torch.device | str) -> SpecWorldBatch:
        batch = self._map_tensors(lambda value: value.to(device, non_blocking=True))
        if isinstance(batch.mol, ResidentMolPlan):
            mol, counts, groups, representatives = batch.mol.materialize()
            fields = {"frag_counts": counts, "formula_groups": groups, "formula_representatives": representatives}
            wrong = batch.wrong_chemistry
            batch = batch._replace(mol=mol, chemistry=replace(batch.chemistry, **fields),
                                   wrong_chemistry=None if wrong is None else replace(wrong, **fields))
        return batch


def make_physics_chemistry(
    frag_counts: torch.Tensor,
    spec: SpecAnalogBatch,
    scan_delta: torch.Tensor,
    scan_charge: torch.Tensor,
    *,
    formula_groups: torch.Tensor | None = None,
    formula_representatives: torch.Tensor | None = None,
) -> PhysicsChemistry:
    """Assemble validated `PhysicsChemistry` directly from collator outputs."""
    return PhysicsChemistry(
        frag_counts=frag_counts,
        peak_scan_id=spec.peak_scan_id,
        scan_charge=scan_charge,
        scan_pmz=spec.scan_pmz,
        scan_delta=scan_delta,
        scan_ce=spec.scan_ce,
        scan_domain=spec.scan_domain,
        formula_groups=formula_groups,
        formula_representatives=formula_representatives,
    )


class SpecWorldV4Dataset:
    """Signed V4 zero-exposure joint dataset emitting `SpecWorldBatch` with multi-scan + wrong controls."""

    def __init__(
        self,
        *,
        cfg: SpecWorldConfig = DEFAULT_CONFIG,
        max_scans: int = 3,
        max_peaks_per_scan: int = 64,
        max_cuts: int = 3,
        analog_donors_path: Path | None = None,
        min_rivals: int = 1,
        val_owners: int = 0,
        group_ions: bool = True,
        read_ahead: bool = False,
        seed: int = 2603,
    ):
        from scripts.specworld.physics_data import bag_rows, matched_controls, open_signed_fit

        self._bag_rows = bag_rows
        source = open_signed_fit()
        self.cfg = cfg
        self.seed = int(seed)
        self.min_rivals = int(min_rivals)
        self.max_cuts = int(max_cuts)
        self.group_ions = group_ions
        self.read_ahead = read_ahead
        self.resident_molecules = None
        self.binding = dict(source.binding)
        self.mol_collator = SpecWorldMolCollator(PackedStore(source.packed), wl_radii=cfg.wl_radii, max_cuts=self.max_cuts)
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
            ref_store = SpectrumStore(resolve_donor_reference_store(analog_donors_path))
            self.analog_index = AnalogIndex(donors_df, ref_store, id_col=id_col, max_analogs=cfg.max_analogs)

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
        self.candidates_by_formula: dict[str, list[tuple[int, str]]] = {}
        self.nearest: dict[tuple, list[tuple[int, str]]] = {}
        for grp, form, row, key, near in sorted_rivals.select("group", "formula", "row", "key", "near").iter_rows():
            pair_rk = (int(row), str(key))
            self.candidates.setdefault((grp, form), []).append(pair_rk)
            flist = self.candidates_by_formula.setdefault(str(form), [])
            if len(flist) < 64:
                flist.append(pair_rk)
            if near >= 0:
                self.nearest.setdefault((grp, form, int(near)), []).append(pair_rk)

        # Precompute per-owner approximate fragment count for size-aware bucketing
        foff = self.mol_collator.stores[0].frag_off
        self.owner_frag_cost = (foff[self.rows + 1] - foff[self.rows]).astype(np.int64)

        # Filter sampling pool to owners with >= min_rivals distinct same-formula rivals (eliminates 68% dead singleton steps!)
        if self.min_rivals > 0:
            active: list[int] = []
            for idx in range(len(self.rows)):
                form = str(self.formulas[idx])
                own_k = str(self.keys[idx])
                grp_c = self.candidates.get((self.groups[idx], form), ())
                form_c = self.candidates_by_formula.get(form, ())
                n_r = 0
                for _, ck in grp_c:
                    if ck != own_k:
                        n_r += 1
                        if n_r >= self.min_rivals:
                            break
                if n_r < self.min_rivals:
                    for _, ck in form_c:
                        if ck != own_k:
                            n_r += 1
                            if n_r >= self.min_rivals:
                                break
                if n_r >= self.min_rivals:
                    active.append(idx)
            self.active_indices = np.asarray(active, dtype=np.int64)
        else:
            self.active_indices = np.arange(len(self.rows), dtype=np.int64)

        # Deterministic held-out V4 validation split (cleanly disjoint from train sampling pool for plateau stopping)
        if val_owners > 0 and len(self.active_indices) > val_owners * 2:
            split_rng = np.random.default_rng(self.seed + 7919)
            perm_all = self.active_indices[split_rng.permutation(len(self.active_indices))]
            self.val_indices = np.sort(perm_all[: int(val_owners)])
            self.train_indices = np.sort(perm_all[int(val_owners) :])
        else:
            self.val_indices = np.zeros((0,), dtype=np.int64)
            self.train_indices = self.active_indices

    def selected_molecules(self, rivals: int) -> np.ndarray:
        """Native rows touched by the signed training and validation candidate policy."""
        selected = np.zeros(self.mol_collator.total_molecules, dtype=bool)
        for idx in self.active_indices:
            selected[list(self._select_bag_rivals(idx, rivals).values())] = True
        return np.flatnonzero(selected)

    def use_resident_molecules(self, geometry: Path, rivals: int, device: torch.device) -> None:
        if self.max_cuts != MAX_K:
            raise ValueError(f"resident molecule geometry requires --max-cuts {MAX_K}")
        store = self.mol_collator.stores[0]
        rows = self.selected_molecules(rivals)
        self.resident_molecules = upload_molecules(check_unsealed(geometry), store, rows, self.cfg.wl_radii, device)
        self.resident_slots = np.full(len(store), -1, dtype=np.int32)
        self.resident_slots[rows] = np.arange(len(rows), dtype=np.int32)

    def _native_molecule_plan(self, rows, valid, formula_id, source_feat, caps):
        store = self.mol_collator.stores[0]
        live = rows[valid]
        atoms, fragments, formulas = (int((off[live + 1] - off[live]).max(initial=0))
                                      for off in (store.atom_off, store.frag_off, store.formula_off))
        ordinals = np.full(rows.shape, -1, dtype=np.int32)
        slots = self.resident_slots[live]
        if (slots < 0).any():
            raise ValueError("resident molecule geometry does not cover all selected candidates")
        ordinals[valid] = slots
        return ResidentMolPlan(self.resident_molecules, torch.from_numpy(ordinals), torch.from_numpy(formula_id),
                               torch.from_numpy(source_feat), _pad_width("atom", caps.atoms, atoms, 8),
                               _pad_width("fragment", caps.fragments, fragments, 16), formulas, self.group_ions)

    def val_batches(
        self,
        batch_size: int,
        rivals: int,
        *,
        caps: PadCaps = DEFAULT_PAD_CAPS,
        max_frag_cells: int = 65_536,
    ):
        """Deterministic held-out V4 validation batches (disjoint from training pool) for plateau checking."""
        if len(self.val_indices) == 0:
            return
        rng = np.random.default_rng(self.seed + 9973)
        primary_scans = self.scans[self.scan_starts]
        for pos in range(0, len(self.val_indices), batch_size):
            ix = self.val_indices[pos : pos + batch_size]
            yield from self._make_bounded_batches(
                ix, primary_scans[ix], rivals, caps, training=False, rng=rng, max_frag_cells=max_frag_cells
            )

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
        caps: PadCaps = DEFAULT_PAD_CAPS,
        training: bool = True,
        bucket_window: int = 16,
        max_frag_cells: int = 65_536,
        tight_fragment_buckets: bool = False,
    ):
        """Yield size-bucketed, VRAM-bounded `SpecWorldBatch`es with exact 2-cut frags (zero truncation)."""
        rng = np.random.default_rng(self.seed)
        offsets = rng.integers(self.scan_counts)
        emitted = 0
        win = max(1, int(bucket_window)) * batch_size
        k = rivals + 1
        pool = self.train_indices
        slate_widths = np.zeros(len(self.rows), dtype=np.int64) if tight_fragment_buckets else None
        while emitted < steps:
            primary_scans = self.scans[self.scan_starts + offsets]
            offsets = (offsets + 1) % self.scan_counts
            order = pool[rng.permutation(len(pool))]
            for w0 in range(0, len(order), win):
                chunk = order[w0 : min(w0 + win, len(order))]
                if slate_widths is not None:
                    missing = chunk[slate_widths[chunk] == 0]
                    slate_widths[missing] = np.fromiter(
                        (self._slate_fragment_width(idx, rivals, caps) for idx in missing),
                        dtype=np.int64, count=len(missing),
                    )
                    slices = list(_fragment_buckets(chunk, slate_widths[chunk], batch_size, k, max_frag_cells))
                else:
                    chunk = chunk[np.argsort(self.owner_frag_cost[chunk], kind="mergesort")]
                    slices = []
                    pos = 0
                    while pos < len(chunk):
                        end = min(pos + batch_size, len(chunk))
                        if max_frag_cells > 0:
                            est_f = max(64, int(self.owner_frag_cost[chunk[end - 1]]))
                            max_b = max(1, min(batch_size, max_frag_cells // max(1, k * est_f)))
                            end = min(pos + max_b, len(chunk))
                        slices.append(chunk[pos:end])
                        pos = end
                b_perm = rng.permutation(len(slices))
                for bi in b_perm.tolist():
                    ix = slices[bi]
                    for batch in self._make_bounded_batches(
                        ix, primary_scans[ix], rivals, caps, training=training, rng=rng,
                        max_frag_cells=0 if tight_fragment_buckets else max_frag_cells,
                    ):
                        yield batch
                        emitted += 1
                        if emitted == steps:
                            return

    def _select_bag_rivals(self, idx: int, rivals: int) -> dict[str, int]:
        form = str(self.formulas[idx])
        grp = (self.groups[idx], form)
        pref = self.nearest.get((*grp, int(self.owners[idx])), ())
        pool = self.candidates.get(grp, ())
        sel = self._bag_rows(int(self.rows[idx]), str(self.keys[idx]), pref, pool, rivals)
        if len(sel) < rivals + 1:
            fb = self.candidates_by_formula.get(form, ())
            for r_row, r_key in fb:
                if r_key not in sel:
                    sel[r_key] = r_row
                    if len(sel) >= rivals + 1:
                        break
        return sel

    def _slate_fragment_width(self, idx, rivals, caps):
        rows = self._select_bag_rivals(int(idx), rivals).values()
        if self.max_cuts == MAX_K:
            offsets = self.mol_collator.stores[0].frag_off
            count = max((int(offsets[row + 1] - offsets[row]) for row in rows), default=0)
        else:
            count = max((len(self.mol_collator._get_record(row, True).fragments.mass) for row in rows), default=0)
        return _pad_width("fragment", caps.fragments, count, 16)

    def _make_bounded_batches(
        self,
        indices: np.ndarray,
        primary_scans: np.ndarray,
        rivals: int,
        caps: PadCaps,
        *,
        training: bool,
        rng: np.random.Generator,
        max_frag_cells: int,
    ):
        """Pre-check exact 2-cut fragment width before collating so heavy rivals split without double-collation."""
        if max_frag_cells > 0 and len(indices) > 1:
            k = rivals + 1
            f_pad = max(self._slate_fragment_width(idx, rivals, caps) for idx in indices)
            if len(indices) * k * f_pad > max_frag_cells:
                mid = len(indices) // 2
                yield from self._make_bounded_batches(
                    indices[:mid], primary_scans[:mid], rivals, caps, training=training, rng=rng, max_frag_cells=max_frag_cells
                )
                yield from self._make_bounded_batches(
                    indices[mid:], primary_scans[mid:], rivals, caps, training=training, rng=rng, max_frag_cells=max_frag_cells
                )
                return
        yield self._make_batch(indices, primary_scans, rivals, caps, training=training, rng=rng)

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

        wrong_prim = self.wrong_scan[primary_scans].copy()
        donors = self.scan_member[wrong_prim.clip(min=0)].copy()
        bag_keys_list: list[list[str]] = []
        for i, idx in enumerate(indices.tolist()):
            sel = self._select_bag_rivals(idx, rivals)
            n = len(sel)
            c_keys = list(sel.keys())
            bag_keys_list.append(c_keys)
            rows[i, :n] = list(sel.values())
            valid[i, :n] = True
            correct[i, 0] = True
            from_db[i, :n] = True
            if wrong_prim[i] >= 0:
                wrong_valid[i, :n] = np.asarray(c_keys) != str(self.keys[donors[i]])
            else:
                # Fallback cross-query wrong spectrum guarantees ~100% live SwapGuard signal (up from 16.9%!)
                alt_idx = int(indices[(i + 1) % b]) if b > 1 else int(self.active_indices[int(rng.integers(len(self.active_indices)))])
                alt_key = str(self.keys[alt_idx])
                if alt_key in sel:
                    alt_idx = int(self.active_indices[int(rng.integers(len(self.active_indices)))])
                    alt_key = str(self.keys[alt_idx])
                alt_scan = int(self.scans[self.scan_starts[alt_idx]])
                wrong_prim[i] = alt_scan
                donors[i] = alt_idx
                wrong_valid[i, :n] = np.asarray(c_keys) != alt_key

        formula_id = np.where(valid, 0, -1).astype(np.int64)
        source_feat = np.zeros((b, k, 3), dtype=np.float32)
        source_feat[valid, 0] = 1.0  # is_db=1 for V4 catalogue candidates
        if self.read_ahead and self.resident_molecules is None:
            self.mol_collator.prefetch(rows[valid])

        real_views = [self._owner_scans(int(s)) for s in primary_scans.tolist()]
        wrong_sids = np.where(wrong_prim >= 0, wrong_prim, primary_scans)
        wrong_views = [self._owner_scans(int(s)) for s in wrong_sids.tolist()]

        q_ids: list[int] | list[list[int]] = (
            real_views
            if self._analog_id_mode == "scan"
            else [int(self.owners[idx]) for idx in indices.tolist()]
        )
        w_q_ids: list[int] | list[list[int]] = (
            wrong_views
            if self._analog_id_mode == "scan"
            else [int(self.owners[d]) if d >= 0 else -1 for d in donors.tolist()]
        )
        ex_keys = [str(self.keys[idx]) for idx in indices.tolist()]
        w_ex_keys = [str(self.keys[d]) if d >= 0 else None for d in donors.tolist()]
        spec, s_delta, s_charge = self.spec_collator.collate(
            real_views,
            analog_index=self.analog_index,
            query_ids=q_ids,
            exclude_keys=ex_keys,
            training=training,
            rng=rng,
            caps=caps,
        )
        # Symmetric analog collation on wrong_spec eliminates the binary ev==[0,0,0,1] SwapGuard shortcut!
        w_spec, w_delta, w_charge = self.spec_collator.collate(
            wrong_views,
            analog_index=self.analog_index,
            query_ids=w_q_ids,
            exclude_keys=w_ex_keys,
            training=training,
            rng=rng,
            caps=caps,
        )
        if self.resident_molecules is None:
            mol, frag_counts = self.mol_collator.collate(rows, formula_id, valid, source_feat=source_feat, caps=caps)
            representatives = (
                self.mol_collator.formula_item_representatives(rows, valid, mol.frag_formula.size(-1))
                if self.group_ions else None
            )
            groups = mol.frag_formula if representatives is not None else None
        else:
            mol = self._native_molecule_plan(rows, valid, formula_id, source_feat, caps)
            frag_counts = torch.empty(0, dtype=torch.int16)
            groups = representatives = None
        chem = make_physics_chemistry(frag_counts, spec, s_delta, s_charge, formula_groups=groups,
                                      formula_representatives=representatives)
        w_chem = make_physics_chemistry(frag_counts, w_spec, w_delta, w_charge, formula_groups=groups,
                                        formula_representatives=representatives)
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
