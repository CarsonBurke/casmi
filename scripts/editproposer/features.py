"""Pack neutral edit graphs with query peaks and atom-local fragment evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.aligned.annotate import annotate_top
from casmi.aligned.pack import top_peaks
from casmi.cache import CSRCache
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, formula_vector, parse_adduct, parse_formula
from casmi.fragments import MolGraph, atom_mask, fragment
from casmi.generate.switch import Graph
from casmi.inverse.annotate import ion_deltas
from casmi.spectra import SpectrumStore
from casmi.structure.graph import graph_cache

MAX_ATOMS = 96
SCANS = 3
PEAKS_PER_SCAN = 24
PEAKS = SCANS * PEAKS_PER_SCAN
BASE_ATOM_FEATURES = len(ELEMENTS) + 5
ATOM_FEATURES = BASE_ATOM_FEATURES + 2
PEAK_FEATURES = 8 + 2 * len(ELEMENTS)
H_INDEX = ELEMENT_INDEX["H"]


def kekule_orders(mol: Chem.Mol | None) -> np.ndarray:
    """Bond orders in published drawn-graph order, or an empty unsupported record."""
    if mol is None or not 2 <= mol.GetNumAtoms() <= MAX_ATOMS or len(Chem.GetMolFrags(mol)) != 1:
        return np.empty(0, np.uint8)
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsotope()
           or a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
        return np.empty(0, np.uint8)
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except (ValueError, RuntimeError):
        return np.empty(0, np.uint8)
    orders = np.array([b.GetBondTypeAsDouble() for b in mol.GetBonds()])
    return orders.astype(np.uint8) if np.isin(orders, [1, 2, 3]).all() else np.empty(0, np.uint8)


def _kekule_chunk(drawings: list[str]):
    orders = [kekule_orders(Chem.MolFromSmiles(s)) for s in drawings]
    return {"kekule_order": np.concatenate(orders)}, {"order_off": np.array([len(x) for x in orders], np.int64)}


class Graphs:
    """Shared drawn atom and endpoint rows plus the cached Kekulé bond layer."""

    def __init__(self, drawings: pl.Series, cache: Path, workers: int):
        drawn = graph_cache()
        extra = CSRCache(cache / "edit_kekule_bond_order_v1", _kekule_chunk, {"order_off": {"kekule_order": ("u1", ())}})
        self.drawn_rows = dict(zip(drawings, drawn.rows(drawings, workers), strict=True))
        self.kekule_rows = dict(zip(drawings, extra.rows(drawings, workers, chunk=256), strict=True))
        self.drawn, self.extra = drawn.columns(), extra.columns()

    def open(self, drawing: str) -> tuple[Graph, np.ndarray] | None:
        row, layer = self.drawn_rows[drawing], self.kekule_rows[drawing]
        a, b = self.drawn["atom_off"][row:row + 2]
        lo, hi = self.drawn["bond_off"][row:row + 2]
        k, end = self.extra["order_off"][layer:layer + 2]
        if k == end:
            return None
        if hi - lo != end - k or not 2 <= b - a <= MAX_ATOMS:
            raise ValueError("Kekulé layer does not bind to the shared drawn graph")
        atoms = self.drawn["atom"][a:b]
        edges = self.drawn["bond"][lo:hi]
        orders = self.extra["kekule_order"][k:end]
        bond = np.zeros((b - a, b - a), dtype=np.int8)
        src, dst = edges.T
        bond[src, dst] = bond[dst, src] = orders
        return Graph(atoms[:, 0], atoms[:, 2], bond), atoms


@dataclass(frozen=True)
class Peaks:
    features: np.ndarray
    valid: np.ndarray
    mz: np.ndarray
    weight: np.ndarray
    delta: np.ndarray


def select_scans(store: SpectrumStore, scans) -> np.ndarray:
    rows = np.asarray(scans, dtype=np.int64)
    if len(rows) <= SCANS:
        return rows
    # Spread acquisitions across collision-energy settings without using
    # corpus source, relative popularity, or the pair labels.
    ce = store.ce[rows, 0]
    rows = rows[np.lexsort((rows, ce))]
    return rows[np.linspace(0, len(rows) - 1, SCANS, dtype=np.int64)]


def pack_peaks(store: SpectrumStore, scans, formula: str) -> Peaks:
    rows = select_scans(store, scans)
    offsets = np.r_[0, np.cumsum(np.minimum(np.diff(store.peak_off)[rows], PEAKS_PER_SCAN))]
    mz, weight = np.zeros(PEAKS, np.float64), np.zeros(PEAKS, np.float32)
    top_peaks(store.mz, store.intensity, store.peak_off, rows, PEAKS_PER_SCAN, mz, weight, offsets)
    features = np.zeros((PEAKS, PEAK_FEATURES), np.float16)
    shifts = np.full((PEAKS, 2), np.nan)
    valid = (np.arange(PEAKS) < offsets[-1]) & (mz > 0) & np.isfinite(mz) & (weight > 0)
    counts = formula_vector(parse_formula(formula)).astype(np.int64)
    mass = (counts * ELEMENT_MASSES).sum()
    for i, row in enumerate(rows):
        sl = slice(offsets[i], offsets[i + 1])
        peaks = mz[sl]
        if not len(peaks):
            continue
        adduct = parse_adduct(store.adducts.names[store.adduct_id[row]]) if store.adduct_id[row] >= 0 else None
        ce = store.ce[row, 0]
        pmz = store.precursor_mz[row]
        x = features[sl]
        x[:, 0] = peaks / 500
        x[:, 1] = (pmz - peaks) / 500 if np.isfinite(pmz) else 0
        x[:, 2] = weight[sl]
        x[:, 3] = np.where(np.isfinite(ce), ce / 100, 0)
        x[:, 4] = (peaks - np.round(peaks)) * 2
        x[:, 7] = mass / 500
        if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
            continue
        shifts[sl] = ion_deltas(adduct.charge, adduct.delta_mass)
        x[:, 5] = adduct.charge
        alt = np.zeros((len(peaks), 1, len(ELEMENTS)), np.uint8)
        n = np.zeros(len(peaks), np.uint8)
        annotate_top(counts, peaks, shifts[sl][0], alt, np.zeros((len(peaks), 1), np.int32),
                     np.zeros((len(peaks), 1), np.uint8), n)
        m = n > 0
        x[:, 6] = np.log1p(n) / 5
        denominator = np.maximum(counts, 1)
        x[m, 8:8 + len(ELEMENTS)] = alt[m, 0] / denominator
        x[m, 8 + len(ELEMENTS):] = (counts - alt[m, 0]) / denominator
    return Peaks(features, valid, mz, weight, shifts)


@dataclass(frozen=True)
class Sites:
    atom: np.ndarray
    membership: np.ndarray
    masses: np.ndarray


def graph_sites(graph: Graph, drawn: np.ndarray) -> Sites:
    n = len(graph)
    src, dst = np.nonzero(np.triu(graph.bonds, 1))
    types = graph.bonds[src, dst]
    stripped = MolGraph(graph.element, graph.hs, np.zeros(n, np.int8),
                        np.column_stack((src, dst)).astype(np.int16), types, np.zeros(len(types), bool))
    fragments = fragment(stripped, max_k=1, max_fragments=2 * n + 1)
    one = fragments.n_cuts == 1
    atom = np.zeros((n, ATOM_FEATURES), dtype=np.float16)
    atom[np.arange(n), graph.element] = 1
    atom[:, len(ELEMENTS):BASE_ATOM_FEATURES] = drawn[:, [1, 2, 4, 5, 8]] / np.array([6, 6, 1, 3, 6])
    return Sites(atom, atom_mask(fragments, n)[one], fragments.masses[one])


def spectral_sites(sites: Sites, spectra: Peaks) -> np.ndarray:
    """Share of parent one-cut fragments containing or excluding an atom that match query peaks."""
    atoms = sites.atom.copy()
    if not len(sites.masses) or not spectra.valid.any():
        return atoms
    m = sites.masses[:, None, None, None]
    ref = (m + spectra.delta[None, spectra.valid, :, None]
           + ELEMENT_MASSES[H_INDEX] * np.arange(-1, 2)[None, None, None, :])
    same = (np.abs(ref - spectra.mz[None, spectra.valid, None, None]) <= .02).any((2, 3))
    support = np.max(same * spectra.weight[spectra.valid], axis=1)
    for col, sides in enumerate((sites.membership, ~sites.membership), BASE_ATOM_FEATURES):
        denom = sides.sum(axis=0).clip(1)
        atoms[:, col] = (support @ sides) / denom
    return atoms
