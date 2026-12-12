"""Exact device staging for a selected cohort of native SpecWorld molecule rows."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from casmi import fragpart, receipt
from casmi.cache import locked
from casmi.e2s.kpack import GROUP_OF, rows_id
from casmi.forward.reference import wl_hashes
from casmi.molstore import GROUPS, MAX_K
from casmi.specworld.contracts import MolBatch
from casmi.specworld.fragment_geometry import PARENT_WIDTH, read_fragments
from casmi.specworld.training import PackedRows

NATIVE_GROUPS = {
    "atom_off": ("atom_feat",),
    "bond_off": ("bonds", "bond_feat"),
    "code_off": ("code",),
    "frag_off": ("frag_lo", "frag_cuts", "frag_cut_bonds", "frag_formula"),
    "formula_off": ("formulas", "formula_mass"),
}
DERIVED_GROUPS = {
    "atom_off": ("wl",),
    "frag_off": ("parents", "complements"),
    "formula_off": ("representatives",),
}
DERIVED_COLUMNS = tuple(name for group in DERIVED_GROUPS.values() for name in group)
DEVICE_DTYPES = {"formulas": np.dtype(np.uint8), "frag_cut_bonds": np.dtype(np.int8),
                 "frag_formula": np.dtype(np.int16)}


def _binding(store, wl_radii):
    if store.part is not None or store.computed:
        raise ValueError("resident SpecWorld geometry requires the full native packed columns")
    native = ("atom_off.npy", "atom_feat.npy", "bond_off.npy", "bonds.npy", "bond_feat.npy", "frag_off.npy",
              "frag_lo.npy", "frag_hi.npy", "frag_cuts.npy", "frag_cut_bonds.npy", "frag_formula.npy",
              "formula_off.npy", "formulas.npy", "formula_mass.npy", "code_off.npy", "code.npy")
    return {"format": "specworld-resident-geometry-v1", "packed_rows": rows_id(store.path), "wl_radii": wl_radii,
            "geometry_recipe": "native-k3-local-cascade-v1",
            "native": {name: receipt.file_identity(store.path / name) for name in native}}


def _output_binding(path):
    return {name: receipt.file_identity(path / f"{name}.npy") for name in (*DERIVED_COLUMNS, "rows")}


def _offsets(store, rows):
    return {name: np.r_[0, np.cumsum((off := getattr(store, name))[rows + 1] - off[rows], dtype=np.int64)]
            for name in NATIVE_GROUPS}


def build_geometry(path: Path, store, rows, wl_radii: int, workers: int) -> None:
    """Persist only values absent from the original pack, in selected native row order."""
    rows = np.asarray(rows, dtype=np.int64)
    if (not len(rows) or (rows[1:] <= rows[:-1]).any() or rows[0] < 0 or rows[-1] >= len(store)):
        raise ValueError("resident geometry needs sorted distinct native rows")
    binding = _binding(store, wl_radii)
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path.parent / f".{path.name}.lock"):
        if path.exists():
            _open_geometry(path, binding, rows)
            return
        offsets = _offsets(store, rows)
        atom, frag, formula = (offsets[group] for group in ("atom_off", "frag_off", "formula_off"))
        with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as scratch:
            stage = Path(scratch) / "geometry"
            stage.mkdir()
            mmap = np.lib.format.open_memmap
            wl = mmap(stage / "wl.npy", "w+", np.int64, (int(atom[-1]), wl_radii))
            parents = mmap(stage / "parents.npy", "w+", np.int16, (int(frag[-1]), PARENT_WIDTH))
            complements = mmap(stage / "complements.npy", "w+", np.int16, (int(frag[-1]),))
            reps = mmap(stage / "representatives.npy", "w+", np.int16, (int(formula[-1]),))

            def fill(bounds):
                begin, end = bounds
                for j in range(begin, end):
                    row = int(rows[j])
                    atoms = store.atoms(row)
                    bonds, bond_feat = store.bond_arrays(row)
                    wl[atom[j]:atom[j + 1]] = wl_hashes(atoms, bonds.astype(np.int64),
                                                        bond_feat[:, 0].astype(np.int64), wl_radii - 1).view(np.int64)
                    cut = read_fragments(store, row, len(atoms), MAX_K, (bonds, bond_feat))
                    table_size = formula[j + 1] - formula[j]
                    if (len(cut.formula_representatives) != table_size
                            or not np.array_equal(cut.formula, store.frag_formula[store.frag_off[row]:store.frag_off[row + 1]])):
                        raise ValueError(f"packed row {row} does not use all native formula IDs")
                    parents[frag[j]:frag[j + 1]] = cut.parent
                    complements[frag[j]:frag[j + 1]] = cut.complement
                    reps[formula[j]:formula[j + 1]] = cut.formula_representatives

            fill((0, 1))  # Warm exact geometry kernels before distributing records.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for begin in range(1, len(rows), 4096):
                    end = min(begin + 4096, len(rows))
                    store.read_ahead(rows[begin:end])
                    list(pool.map(fill, ((start, min(start + 64, end)) for start in range(begin, end, 64))))
            for values in (wl, parents, complements, reps):
                values.flush()
            np.save(stage / "rows.npy", rows, allow_pickle=False)
            if _binding(store, wl_radii) != binding:
                raise ValueError("native molecular geometry changed during the build")
            receipt.write(stage / "receipt.json", binding | {"outputs": _output_binding(stage)})
            stage.rename(path)


def _open_geometry(path, binding, rows):
    if (json.loads((path / "receipt.json").read_text()) != binding | {"outputs": _output_binding(path)}
            or not np.array_equal(np.load(path / "rows.npy", mmap_mode="r", allow_pickle=False), rows)):
        raise ValueError(f"resident geometry {path} binds another native cohort or WL configuration")
    columns = {name: np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in DERIVED_COLUMNS}
    shapes = {"wl": (binding["wl_radii"],), "parents": (PARENT_WIDTH,), "complements": (), "representatives": ()}
    if any(values.shape[1:] != shapes[name] or values.dtype != (np.int64 if name == "wl" else np.int16)
           for name, values in columns.items()):
        raise ValueError(f"resident geometry {path} has incompatible column layouts")
    return columns


@triton.jit
def _unpack_membership(LO, HI, ATOM, OUT, size, atoms, fragments, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    atom = i % atoms
    fragment = i // atoms
    low = tl.load(LO + fragment, (i < size) & (atom < 64), other=0).to(tl.uint64)
    high = tl.load(HI + fragment, (i < size) & (atom >= 64), other=0).to(tl.uint64)
    valid = tl.load(ATOM + (fragment // fragments) * atoms + atom, i < size, other=False)
    present = ((low | high) >> (atom % 64)) & 1
    tl.store(OUT + i, (present != 0) & valid, i < size)


@triton_op("casmi::specworld_resident_membership", mutates_args={})
def _cuda_membership(low: torch.Tensor, high: torch.Tensor, atom: torch.Tensor) -> torch.Tensor:
    width = atom.shape[-1]
    result = torch.empty((*low.shape, width), dtype=torch.bool, device=low.device)
    wrap_triton(_unpack_membership)[(triton.cdiv(result.numel(), 512),)](
        low, high, atom, result, result.numel(), width, low.shape[-1], 512,
    )
    return result


def _allocate_native(name, length, device):
    dtype, shape = (np.uint8, ()) if name == "code" else GROUPS[GROUP_OF[name]][name]
    dtype = DEVICE_DTYPES.get(name, np.dtype(dtype))
    if dtype.kind == "u" and dtype.itemsize > 1:
        dtype = np.dtype(f"i{dtype.itemsize}")
    result = torch.empty((length + 1, *shape), dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype,
                         device=device)
    result[0].zero_()
    return result


def upload_molecules(path: Path, store, rows, wl_radii: int, device: torch.device) -> ResidentMolecules:
    """Stream the existing native columns and their derived sidecar into indexed columns."""
    derived = _open_geometry(path, _binding(store, wl_radii), rows)
    offsets = _offsets(store, rows)
    wide = np.diff(offsets["atom_off"]) > 64
    high_offsets = np.r_[0, np.cumsum(np.diff(offsets["frag_off"]) * wide, dtype=np.int64)]
    native = {name: _allocate_native(name, int(offsets[group][-1]), device)
              for group, names in NATIVE_GROUPS.items() for name in names}
    native["frag_hi"] = _allocate_native("frag_hi", int(high_offsets[-1]), device)
    def copy_codes(dst, selected):
        fragpart.copy_rows(dst, store.code, store.code_off, selected, 1)

    copies = store.column_copies([name for name in native if name != "code"]) + [("code", copy_codes)]
    chunk_rows = 512
    for begin in range(0, len(rows), chunk_rows):
        end = min(begin + chunk_rows, len(rows))
        selected = rows[begin:end]
        store.read_ahead(selected)
        for name, copy in copies:
            off = high_offsets if name == "frag_hi" else offsets[GROUP_OF[name]]
            lo, hi = int(off[begin]), int(off[end])
            if hi == lo:
                continue
            target = native[name]
            staged = torch.empty((hi - lo, *target.shape[1:]), dtype=target.dtype, pin_memory=device.type == "cuda")
            source = selected[wide[begin:end]] if name == "frag_hi" else selected
            values = staged.numpy().reshape(-1)
            if name in DEVICE_DTYPES:
                raw = np.empty(values.shape, dtype=GROUPS[GROUP_OF[name]][name][0])
                copy(raw, source)
                bounds = np.iinfo(values.dtype)
                if raw.min(initial=0) < bounds.min or raw.max(initial=0) > bounds.max:
                    raise ValueError(f"native column {name} exceeds its exact resident dtype {values.dtype}")
                values[:] = raw
            else:
                copy(values, source)
            target[lo + 1:hi + 1].copy_(staged, non_blocking=True)

    tables = []
    for group, names in NATIVE_GROUPS.items():
        off = offsets[group]
        local = tuple(native[name] for name in names)
        extras = DERIVED_GROUPS.get(group, ())
        if extras:
            side = PackedRows.upload(off, tuple(derived[name] for name in extras), device)
            columns = local + side.columns
            device_off = side.offsets
        else:
            columns = local
            device_off = torch.from_numpy(off).to(device)
        tables.append(PackedRows(device_off, columns))
    high_words = PackedRows(torch.from_numpy(high_offsets).to(device), (native["frag_hi"],))
    return ResidentMolecules(*tables, high_words=high_words)


@dataclass(frozen=True)
class ResidentMolecules:
    """Native row groups share ordinals, with a zero sentinel in each flat column."""

    atoms: PackedRows  # atom features, signed view of WL hashes
    bonds: PackedRows  # endpoints, chemistry
    codes: PackedRows  # flattened square pair codes, at the native atom stride
    fragments: PackedRows  # low mask words, cuts, local bond IDs, formula IDs, parents, complements
    formulas: PackedRows  # counts, mass, first fragment slot of each formula
    high_words: PackedRows  # high mask words only for molecules with more than 64 atoms

    @property
    def nbytes(self):
        tables = (self.atoms, self.bonds, self.codes, self.fragments, self.formulas, self.high_words)
        return sum(tensor.nbytes for table in tables for tensor in (table.offsets, *table.columns))

    @staticmethod
    def _lengths(table, rows):
        safe = rows.clamp_min(0)
        return table.offsets[safe], (table.offsets[safe + 1] - table.offsets[safe]).masked_fill(rows < 0, 0)

    def batch(self, rows, formula_id, source, atom_width, fragment_width, formula_width):
        """Assemble the original dense kernel input entirely by indexing on the device."""
        axis = torch.arange(atom_width, device=rows.device)
        atom_mask, (atom, wl) = self.atoms.bucket(rows, axis)
        first_code, _ = self._lengths(self.codes, rows)
        n_atom = atom_mask.sum(-1)
        pair_valid = atom_mask[..., :, None] & atom_mask[..., None, :]
        pair = first_code[..., None, None] + axis[:, None] * n_atom[..., None, None] + axis + 1
        code = self.codes.columns[0][torch.where(pair_valid, pair, 0)].long()

        frag_axis = torch.arange(fragment_width, device=rows.device)
        frag_valid, (low, cuts, cut_bonds, formula, parents, complement) = self.fragments.bucket(rows, frag_axis)
        _, (high,) = self.high_words.bucket(rows, frag_axis)
        if low.is_cuda:
            membership = _cuda_membership(low, high, atom_mask)
        else:
            word = torch.where(axis < 64, low[..., None], high[..., None])
            membership = ((word >> (axis % 64)) & 1).bool() & atom_mask[..., None, :]

        first_bond, n_bond = self._lengths(self.bonds, rows)
        bond_valid = frag_valid[..., None] & (cut_bonds >= 0) & (cut_bonds < n_bond[..., None, None])
        bond_index = torch.where(bond_valid, first_bond[..., None, None] + cut_bonds + 1, 0)
        endpoints, chemistry = (column[bond_index].to(torch.int16) for column in self.bonds.columns)
        edges = torch.cat((endpoints.masked_fill(~bond_valid[..., None], -1), chemistry), dim=-1)

        first_formula, _ = self._lengths(self.formulas, rows)
        formula_index = torch.where(frag_valid, first_formula[..., None] + formula + 1, 0)
        counts = self.formulas.columns[0][formula_index].to(torch.int16)
        masses = self.formulas.columns[1][formula_index]
        _, n_formula = self._lengths(self.formulas, rows)
        torch._assert_async((n_formula <= formula_width).all(), "packed formulas exceed the bucket capacity")
        formula_axis = torch.arange(formula_width, device=rows.device)
        formula_valid = formula_axis < n_formula[..., None]
        formula_slot = torch.where(formula_valid, first_formula[..., None] + formula_axis + 1, 0)
        representatives = self.formulas.columns[2][formula_slot].to(torch.int32).masked_fill(~formula_valid, -1)
        return MolBatch(
            atom.to(torch.float32), atom_mask, code, wl, rows >= 0, formula_id,
            frag_mask=membership, frag_mass=masses, frag_valid=frag_valid, source_feat=source,
            frag_cuts=cuts.masked_fill(~frag_valid, -1), frag_formula=formula.to(torch.int32).masked_fill(~frag_valid, -1),
            frag_cut_edges=edges, frag_parent=parents.masked_fill(~frag_valid[..., None], -1),
            frag_complement=complement.masked_fill(~frag_valid, -1),
        ), counts, representatives


@dataclass(frozen=True)
class ResidentMolPlan:
    store: ResidentMolecules
    rows: torch.Tensor
    formula_id: torch.Tensor
    source: torch.Tensor
    atom_width: int
    fragment_width: int
    formula_width: int
    group_ions: bool

    def materialize(self):
        if self.rows.device != self.store.atoms.offsets.device:
            raise ValueError("molecular row plan and native pack must be on the same device")
        mol, counts, representatives = self.store.batch(
            self.rows, self.formula_id, self.source, self.atom_width, self.fragment_width, self.formula_width,
        )
        grouped = self.group_ions and 0 < self.formula_width < self.fragment_width
        return mol, counts, mol.frag_formula if grouped else None, representatives if grouped else None
