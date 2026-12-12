"""Graph-only and raw acquisition inputs for NeuralMS."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from casmi.chem import ELEMENTS, adduct_carrier, formula_vector, parse_adduct
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_BOND_CODES
from casmi.spectra import SpectrumStore

GRAPH_FILES = ("atom_off", "atom_feat", "code_off", "code")
FAMILIES = ("proton", "Na", "K", "NH4", "Cl", "formate", "acetate", "other")
PAD_MZ = float("inf")


class GraphStore:
    """Read atom features and precomputed bond/SPD codes from a packed row space."""

    def __init__(self, path: Path):
        self.path = Path(path)
        for name in GRAPH_FILES:
            setattr(self, name, np.asarray(np.load(self.path / f"{name}.npy", mmap_mode="r")))
        if len(self.atom_off) != len(self.code_off):
            raise ValueError(f"{path}: inconsistent graph offsets")

    def __len__(self):
        return len(self.atom_off) - 1

    def graph(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= row < len(self):
            raise IndexError(row)
        start, stop = self.atom_off[row:row + 2]
        lo, hi = self.code_off[row:row + 2]
        size = stop - start
        return self.atom_feat[start:stop], self.code[lo:hi].reshape(size, size)


def graph_from_smiles(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """Featurize an unseen drawing with the same graph features and cutoff as the packed store."""
    from rdkit import Chem

    from casmi.forward.data import MAX_SPD
    from casmi.structure.graph import clipped, drawn_graph

    mol = Chem.MolFromSmiles(smiles)
    atoms, ends, bonds = drawn_graph(mol)
    size = len(atoms)
    if not size:
        raise ValueError(f"unsupported drawn graph: {smiles}")
    distance = np.minimum(Chem.GetDistanceMatrix(mol), MAX_SPD + 1).astype(np.uint8)
    bond_type = np.zeros((size, size), np.uint8)
    if len(bonds):
        u, v = ends.T
        bond_type[u, v] = bond_type[v, u] = bonds[:, 0]
    return clipped(atoms), distance * N_BOND_CODES + bond_type


def collate_graphs(graphs, *, align=16):
    size = max(len(atom) for atom, _ in graphs)
    width = max(align, (size + align - 1) // align * align)
    atoms = np.zeros((len(graphs), width, 9), np.int8)
    code = np.zeros((len(graphs), width, width), np.uint8)
    mask = np.zeros((len(graphs), width), bool)
    for i, (atom, pair_code) in enumerate(graphs):
        n = len(atom)
        if not n:
            raise ValueError("cannot collate an empty molecular graph")
        atoms[i, :n], code[i, :n, :n], mask[i, :n] = atom, pair_code, True
    return atoms, code, mask


@lru_cache(maxsize=128)
def acquisition(adduct: str):
    ion = parse_adduct(adduct)
    if ion is None or ion.n_mol != 1:
        raise ValueError(f"unsupported single-molecule adduct: {adduct}")
    _, retained = adduct_carrier(adduct)
    family = {
        (("Na", 1),): "Na", (("K", 1),): "K", (("H", 4), ("N", 1)): "NH4",
        (("Cl", 1),): "Cl", (("C", 1), ("H", 1), ("O", 2)): "formate",
        (("C", 2), ("H", 3), ("O", 2)): "acetate",
    }
    name = "proton" if retained is None else family.get(tuple(sorted(retained.items())), "other")
    delta = {"H": ion.charge} if retained is None else retained
    return FAMILIES.index(name), ion.charge, formula_vector(delta).astype(np.int8)


class ScanBatch(NamedTuple):
    mz: np.ndarray
    weight: np.ndarray
    ce: np.ndarray
    noise: np.ndarray
    adduct: np.ndarray
    charge: np.ndarray
    carrier: np.ndarray


def collate_scans(store: SpectrumStore, rows, *, adducts=None, max_peaks=None, align=16) -> ScanBatch:
    rows = np.asarray(rows, dtype=np.intp)
    if adducts is None:
        adducts = [
            store.adducts.names[store.adduct_id[i]] if store.adduct_id[i] >= 0 else store.meta["adduct"][int(i)]
            for i in rows
        ]
    if len(adducts) != len(rows):
        raise ValueError("expected one adduct name per scan")
    width = int(np.max(store.peak_off[rows + 1] - store.peak_off[rows]))
    if max_peaks is not None:
        width = min(width, max_peaks)
    width = max(align, (width + align - 1) // align * align)
    mz = np.full((len(rows), width), PAD_MZ, np.float32)
    weight = np.zeros_like(mz)
    noise = np.zeros_like(mz)
    family = np.empty(len(rows), np.int64)
    charge = np.empty(len(rows), np.int8)
    carrier = np.empty((len(rows), len(ELEMENTS)), np.int8)
    for j, (row, adduct) in enumerate(zip(rows, adducts, strict=True)):
        mass, intensity = store.peaks(row)
        if max_peaks is not None and len(mass) > max_peaks:
            take = np.argpartition(intensity, -max_peaks)[-max_peaks:]
            mass, intensity = mass[take], intensity[take]
        if not len(mass) or not np.isfinite(mass).all() or not np.isfinite(intensity).all():
            raise ValueError(f"empty or nonfinite physical spectrum {row}")
        if (mass <= 0).any() or (intensity < 0).any() or not intensity.any():
            raise ValueError(f"invalid physical spectrum {row}")
        if np.any(mass[1:] < mass[:-1]):
            order = np.argsort(mass, kind="stable")
            mass, intensity = mass[order], intensity[order]
        n = len(mass)
        mz[j, :n] = mass
        w = np.sqrt(intensity)
        weight[j, :n] = w / w.sum()
        # Uniform background integrated over nonoverlapping observed centroid windows.
        radius = np.maximum(MATCH_ABS, mass * (MATCH_PPM * 1e-6))
        mid = (mass[1:] + mass[:-1]) * 0.5
        lo = np.maximum(mass - radius, np.r_[0., mid])
        hi = np.minimum(mass + radius, np.r_[mid, np.inf])
        span = max(float(np.nan_to_num(store.precursor_mz[row], nan=0.)), mass[-1] + radius[-1])
        noise[j, :n] = np.maximum(hi - lo, 1e-8) / span
        family[j], charge[j], carrier[j] = acquisition(adduct)
    return ScanBatch(mz, weight, store.ce[rows], noise, family, charge, carrier)


def to_device(arrays, device):
    return tuple(torch.as_tensor(x).to(device, non_blocking=True) for x in arrays)
