"""Signed V4 molecular graphs and measured spectrum inputs for the discrete bridge."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit
from rdkit import Chem, rdBase

from casmi import receipt, usage
from casmi.specworld.discrete_editor import align_bridge
from scripts.specworld.flow_data import FlowBatch, FlowData
from scripts.specworld.train_generator import ATOM_WIDTH_MULTIPLE, ATOMIC_NUMBERS, HYDROGEN, _mmap
from scripts.specworld.train_graph_autoencoder import OracleGraphData

FORMAT = "casmi-specworld-v4-packed-bond-order-v1"
DEFAULT_KEKULE = Path("data/cache/specworld_v4_bond_order_v1")
ARRAYS = ("rows", "offsets", "orders", "supported")
AROMATIC_ORDER = 4
BOND_TYPES = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
RDKit_ORDERS = {bond_type: code for code, bond_type in enumerate(BOND_TYPES) if 1 <= code <= 3}
FORMULA_ELEMENT_ORDER = np.argsort(ATOMIC_NUMBERS).astype(np.int64)


def kekule_orders(atom_feat, bonds, orders):
    """Convert one packed aromatic graph to integral bond orders in its native edge order."""
    mol = Chem.RWMol()
    for feat in atom_feat:
        atom = Chem.Atom(int(ATOMIC_NUMBERS[feat[0]]))
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(int(feat[2]))
        atom.SetFormalCharge(int(feat[3]) - 2)
        atom.SetIsAromatic(bool(feat[4]))
        mol.AddAtom(atom)
    for (a, b), order in zip(bonds, orders, strict=True):
        mol.AddBond(int(a), int(b), BOND_TYPES[order])
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        mol.UpdatePropertyCache(strict=True)
        return np.fromiter((RDKit_ORDERS[b.GetBondType()] for b in mol.GetBonds()), np.uint8, len(orders))
    except (ValueError, RuntimeError, KeyError):
        return None


@njit(cache=True, nogil=True)
def _copy_orders(rows, packed_off, bond_feat, offsets, orders):
    aromatic = np.zeros(len(rows), np.bool_)
    for i, row in enumerate(rows):
        for rank in range(packed_off[row + 1] - packed_off[row]):
            order = bond_feat[packed_off[row] + rank, 0]
            aromatic[i] |= order == AROMATIC_ORDER
            orders[offsets[i] + rank] = order
    return aromatic


@njit(cache=True, nogil=True)
def _labels_supported(rows, atom_off, atom, packed_off, endpoints, offsets, orders):
    valid = np.ones(len(rows), np.bool_)
    for i, row in enumerate(rows):
        start = atom_off[row]
        n = atom_off[row + 1] - start
        valence = atom[start:start + n, 2].copy()
        component = np.arange(n)
        n_components = n
        for rank in range(offsets[i + 1] - offsets[i]):
            order = orders[offsets[i] + rank]
            if not 1 <= order <= 3:
                valid[i] = False
                break
            a, b = endpoints[packed_off[row] + rank]
            valence[a] += order
            valence[b] += order
            while a != component[a]:
                a = component[a]
            while b != component[b]:
                b = component[b]
            if a != b:
                component[b] = a
                n_components -= 1
        valid[i] &= n_components == 1
        for a in range(n):
            valid[i] &= min(valence[a], 6) == atom[start + a, 8]
    return valid


def _population(flow):
    return np.r_[flow.fit, flow.held]


def _binding(flow):
    graph = flow.graph_data.source.binding
    return {"corpus": graph["corpus"], "audit": graph["audit"], "packed_rows": graph["packed_rows"],
            "graph_files": {name: graph["packed_physics"][f"{name}.npy"] for name in
                            ("atom_off", "atom_feat", "bond_off", "bonds", "bond_feat")},
            "copy_components": flow.binding["copy_components"],
            "flow_gradient_owners_sha256": flow.binding["flow_gradient_owners_sha256"],
            "flow_held_keys_sha256": flow.binding["flow_held_keys_sha256"]}


def build(output: Path):
    """Build one order per native edge, visiting each distinct admitted aromatic drawing once."""
    start = perf_counter()
    flow = FlowData(analogs=False)
    if (output / "manifest.json").is_file():
        return BondOrders.open(output, flow).binding
    graph = flow.graph_data
    packed_off = _mmap(graph.source.packed, "bond_off")
    endpoints = _mmap(graph.source.packed, "bonds")
    bond_feat = _mmap(graph.source.packed, "bond_feat")
    rows = np.unique(graph.rows[_population(flow)])
    offsets = np.r_[0, np.cumsum(packed_off[rows + 1] - packed_off[rows], dtype=np.int64)]
    orders = np.empty(offsets[-1], np.uint8)
    aromatic = _copy_orders(rows, packed_off, bond_feat, offsets, orders)
    kekule_start = perf_counter()
    for i in np.flatnonzero(aromatic):
        row = rows[i]
        atom = graph.atom[graph.atom_offsets[row]:graph.atom_offsets[row + 1]]
        edges = endpoints[packed_off[row]:packed_off[row + 1]]
        order = orders[offsets[i]:offsets[i + 1]]
        labels = kekule_orders(atom, edges, order)
        if labels is not None:
            order[:] = labels
    kekule_s = perf_counter() - kekule_start
    supported = _labels_supported(rows, graph.atom_offsets, graph.atom, packed_off, endpoints, offsets, orders)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
        stage = Path(temp)
        for name, values in zip(ARRAYS, (rows, offsets, orders, supported), strict=True):
            np.save(stage / f"{name}.npy", values, allow_pickle=False)
        report = {"format": FORMAT, "inputs": _binding(flow),
                  "outputs": {name: receipt.file_digest(stage / f"{name}.npy") for name in ARRAYS},
                  "builder": receipt.file_digest(Path(__file__)), "rdkit": rdBase.rdkitVersion,
                  "rows": len(rows), "bonds": len(orders), "aromatic_rows": int(aromatic.sum()),
                  "unsupported_rows": int((~supported).sum()), "kekule_wall_s": kekule_s,
                  "wall_s": perf_counter() - start, "process": usage.process()}
        receipt.write(stage / "manifest.json", report)
        stage.rename(output)
    return report


@dataclass(frozen=True)
class BondOrders:
    binding: dict
    offsets: np.ndarray
    orders: np.ndarray
    member_row: np.ndarray
    member_supported: np.ndarray
    packed_off: np.ndarray
    endpoints: np.ndarray

    @classmethod
    def open(cls, path, flow):
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["format"] != FORMAT or manifest["inputs"] != _binding(flow):
            raise ValueError("packed bond-order sidecar addresses another signed graph roster")
        for name in ARRAYS:
            if receipt.file_digest(path / f"{name}.npy") != manifest["outputs"][name]:
                raise ValueError(f"changed packed bond-order data: {name}")
        rows, offsets, orders, supported = (_mmap(path, name) for name in ARRAYS)
        graph = flow.graph_data
        population = _population(flow)
        packed_off = _mmap(graph.source.packed, "bond_off")
        endpoints = _mmap(graph.source.packed, "bonds")
        if not np.array_equal(rows, np.unique(graph.rows[population])):
            raise ValueError("packed bond-order rows do not equal the clean-fit and held graph roster")
        if (offsets.shape != (len(rows) + 1,) or offsets[0] != 0 or offsets[-1] != len(orders)
                or not np.array_equal(np.diff(offsets), packed_off[rows + 1] - packed_off[rows])
                or orders.dtype != np.uint8 or supported.dtype != np.bool_ or supported.shape != rows.shape):
            raise ValueError("packed bond-order sidecar has inconsistent edge geometry")
        member_row = np.full(len(graph.rows), -1, np.int32)
        member_row[population] = np.searchsorted(rows, graph.rows[population])
        hydrogen = _hydrogen_totals(graph.rows[population], graph.atom_offsets, graph.atom)
        member_supported = np.zeros(len(graph.rows), bool)
        member_supported[population] = supported[member_row[population]] & (hydrogen == graph.counts[population, HYDROGEN])
        return cls(manifest, offsets, orders, member_row, member_supported, packed_off, endpoints)


@njit(cache=True, nogil=True)
def _hydrogen_totals(rows, atom_off, atom):
    result = np.zeros(len(rows), np.int16)
    for i, row in enumerate(rows):
        result[i] = atom[atom_off[row]:atom_off[row + 1], 2].sum()
    return result


@njit(cache=True, nogil=True)
def _formula_slots(formulas, width):
    elements = np.zeros((len(formulas), width), np.int64)
    for i, counts in enumerate(formulas):
        slot = 0
        for e in FORMULA_ELEMENT_ORDER:
            if e == HYDROGEN:
                continue
            end = slot + counts[e]
            elements[i, slot:end] = ATOMIC_NUMBERS[e]
            slot = end
    return elements


@njit(cache=True, nogil=True)
def _read_graphs(members, width, rows, atom_counts, atom_off, atom, permutation_off, permutation,
                 packed_off, endpoints, member_row, member_supported, offsets, orders):
    elements = np.zeros((len(members), width), np.int64)
    charges = np.zeros(elements.shape, np.uint8)
    hydrogens = np.zeros_like(charges)
    bonds = np.zeros((len(members), width, width), np.uint8)
    slot = np.empty(width, np.int16)
    for i, member in enumerate(members):
        if member < 0 or not member_supported[member]:
            continue
        row = rows[member]
        start, native = atom_off[row], permutation_off[member]
        side = member_row[member]
        for a in range(atom_counts[member]):
            u = permutation[native + a]
            slot[u] = a
            elements[i, a] = ATOMIC_NUMBERS[atom[start + u, 0]]
            charges[i, a] = atom[start + u, 3]
            hydrogens[i, a] = atom[start + u, 2]
        for rank in range(offsets[side + 1] - offsets[side]):
            u, v = endpoints[packed_off[row] + rank]
            a, b = slot[u], slot[v]
            bonds[i, a, b] = bonds[i, b, a] = orders[offsets[side] + rank]
    return elements, charges, hydrogens, bonds


@dataclass(frozen=True)
class DiscreteBatch(FlowBatch):
    elements: np.ndarray
    bonds: np.ndarray | None
    charges: np.ndarray | None
    hydrogens: np.ndarray | None
    valid: np.ndarray
    donor_elements: np.ndarray
    donor_bonds: np.ndarray
    donor_charges: np.ndarray
    donor_hydrogens: np.ndarray
    donor_to_query: np.ndarray
    bridge_bonds: np.ndarray
    bridge_charges: np.ndarray


class DiscreteData:
    """Join exact labels and admissible donor graphs to the existing signed query batches."""

    def __init__(self, kekule_path=DEFAULT_KEKULE, *, graph_data=None,
                 max_scans=3, max_peaks=48, max_analogs=4, analog_peaks=48):
        self.flow = flow = FlowData(max_scans, max_peaks, max_analogs, analog_peaks, graph_data=graph_data)
        self.kekule = BondOrders.open(kekule_path, flow)
        self.graph_data: OracleGraphData = flow.graph_data
        self.fit, self.selection, self.locked, self.held = flow.fit, flow.selection, flow.locked, flow.held
        self.raw, self.vocab, self.owners, self.keys = flow.raw, flow.vocab, flow.owners, flow.keys
        self.binding, self.kekule_binding = flow.binding, self.kekule.binding

    def _graphs(self, members, width):
        graph, cache = self.graph_data, self.kekule
        return _read_graphs(members, width, graph.rows, graph.atom_counts, graph.atom_offsets, graph.atom,
                            graph.permutation_offsets, graph.permutation, cache.packed_off, cache.endpoints,
                            cache.member_row, cache.member_supported, cache.offsets, cache.orders)

    def batches(self, batch_size, *, split="fit", owner_indices=None, skip_batches=0, include_targets=True):
        for batch in self.flow.batches(batch_size, split=split, owner_indices=owner_indices, skip_batches=skip_batches):
            charges = hydrogens = bonds = None
            if include_targets:
                _, charges, hydrogens, bonds = self._graphs(batch.indices, batch.atom_width)
            elements = _formula_slots(batch.formulas, batch.atom_width)
            scans = batch.donor_scans
            donors = np.where(scans >= 0, self.flow.scan_member[np.maximum(scans, 0)], -1)
            keep = (donors >= 0) & self.kekule.member_supported[np.maximum(donors, 0)]
            donor_count = int(np.max(self.graph_data.atom_counts[donors[keep]], initial=1))
            stride = ATOM_WIDTH_MULTIPLE
            donor_width = stride * ((donor_count + stride - 1) // stride)
            donor_elements, donor_charges, donor_hydrogens, donor_bonds = self._graphs(donors.ravel(), donor_width)
            donor_elements = donor_elements.reshape(*donors.shape, donor_width)
            donor_charges = donor_charges.reshape(donor_elements.shape)
            donor_hydrogens = donor_hydrogens.reshape(donor_elements.shape)
            donor_bonds = donor_bonds.reshape(*donor_elements.shape, donor_width)
            mapping, bridge_bonds, bridge_charges = align_bridge(elements, donor_elements, donor_charges, donor_bonds)
            yield DiscreteBatch(batch.indices, batch.formulas, batch.spectra, batch.analog_adduct, scans,
                                batch.query_scans, batch.atom_width, elements, bonds, charges, hydrogens,
                                self.kekule.member_supported[batch.indices], donor_elements, donor_bonds,
                                donor_charges, donor_hydrogens, mapping, bridge_bonds, bridge_charges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    prep = commands.add_parser("build")
    prep.add_argument("--output", type=Path, default=DEFAULT_KEKULE)
    args = parser.parse_args()
    with usage.Scope() as scope:
        manifest = build(args.output)
    print(json.dumps({"manifest": manifest, "usage": scope.report()}))


if __name__ == "__main__":
    main()
