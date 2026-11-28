from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import formula_vector, parse_formula
from casmi.molstore import atom_features, bond_features
from casmi.specworld.discrete_generator import MASK_BOND, MASK_CHARGE
from scripts.specworld.discrete_data import (
    DiscreteData,
    _formula_slots,
    _labels_supported,
    _read_graphs,
    align_bridge,
    kekule_orders,
)
from scripts.specworld.flow_data import FlowBatch


def test_locked_collation_never_reads_target_graph_slots(monkeypatch):
    item = FlowBatch(
        np.array([0]), np.array([formula_vector(parse_formula("C2H6"))]), (),
        None, np.array([[0]]), (np.array([1]),), 8,
    )
    data = DiscreteData.__new__(DiscreteData)
    data.flow = SimpleNamespace(scan_member=np.array([1, 0]), batches=lambda *args, **kwargs: iter((item,)))
    data.graph_data = SimpleNamespace(atom_counts=np.array([2, 2]))
    data.kekule = SimpleNamespace(member_supported=np.array([True, True]))

    def only_donor(rows, width):
        np.testing.assert_array_equal(rows, [1])
        elements = np.zeros((1, width), dtype=np.int64)
        orders = np.zeros((1, width, width), dtype=np.uint8)
        elements[0, :2] = 6
        orders[0, 0, 1] = orders[0, 1, 0] = 1
        return elements, np.zeros_like(elements), np.zeros_like(elements), orders

    monkeypatch.setattr(data, "_graphs", only_donor)
    (result,) = data.batches(1, split="locked", include_targets=False)
    assert result.bonds is result.charges is result.hydrogens is None
    np.testing.assert_array_equal(result.elements[0, :2], [6, 6])
    assert result.bridge_bonds[0, 0, 1] == 1


@pytest.mark.parametrize("smiles", ["c1ccc2ccccc2c1", "c1cc[nH]c1", "c1cc[nH+]cc1", "c1ccc(-C#N)cc1"])
def test_signed_native_aromatic_edges_can_be_kekulized_in_place(smiles):
    reference = Chem.MolFromSmiles(smiles)
    atoms = atom_features(reference)
    endpoints, features = bond_features(reference)
    labels = kekule_orders(atoms, endpoints, features[:, 0])
    assert labels is not None
    assert set(labels.tolist()) <= {1, 2, 3}
    assert np.array_equal(labels[features[:, 0] != 4], features[features[:, 0] != 4, 0])

    mol = Chem.RWMol(reference)
    for (a, b), label in zip(endpoints, labels, strict=True):
        bond = mol.GetBondBetweenAtoms(int(a), int(b))
        bond.SetBondType((None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)[label])
        bond.SetIsAromatic(False)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(False)
    Chem.SanitizeMol(mol)
    assert Chem.MolToSmiles(mol) == Chem.MolToSmiles(reference)
    assert CalcMolFormula(mol) == CalcMolFormula(reference)


def test_alignment_transfers_only_positive_element_matched_edges():
    slots = np.array([[6, 6, 7, 8, 0, 0], [6, 6, 0, 0, 0, 0]])
    donor = np.array([[[6, 6, 6, 7, 9, 0], [6, 8, 0, 0, 0, 0]], np.zeros((2, 6), int)])
    charges = np.full(donor.shape, 2, dtype=np.uint8)
    charges[0, 0, 3] = 3
    bonds = np.zeros((*donor.shape, donor.shape[-1]), np.uint8)
    for k, a, b, order in [(0, 0, 1, 1), (0, 1, 3, 2), (0, 2, 3, 1), (0, 3, 4, 1), (1, 0, 1, 2)]:
        bonds[0, k, a, b] = bonds[0, k, b, a] = order
    mapping, bridge, charge = align_bridge(slots, donor, charges, bonds)
    assert mapping.tolist() == [[[0, 1, -1, 2, -1, -1], [0, 3, -1, -1, -1, -1]], [[-1] * 6] * 2]
    assert bridge[0, 0, 1] == bridge[0, 1, 0] == 1
    assert bridge[0, 1, 2] == bridge[0, 2, 1] == 2
    assert bridge[0, 0, 2] == bridge[0, 0, 3] == MASK_BOND
    assert bridge[1, 0, 1] == MASK_BOND
    assert not bridge[:, :, 4:].any()
    assert not bridge.diagonal(axis1=-1, axis2=-2).any()
    assert charge.tolist() == [[2, 2, 3, MASK_CHARGE, 0, 0], [MASK_CHARGE, MASK_CHARGE, 0, 0, 0, 0]]


def test_native_sparse_targets_keep_charge_and_elements_in_formula_slots():
    mol = Chem.MolFromSmiles("O=C[NH3+]")
    atom = atom_features(mol)
    edges, feats = bond_features(mol)
    atom_off, edge_off = np.array([0, 3]), np.array([0, 2])
    order, rows = feats[:, 0].astype(np.uint8), np.array([0])
    supported = _labels_supported(rows, atom_off, atom, edge_off, edges, edge_off, order)
    assert supported.tolist() == [True]
    assert _labels_supported(rows, atom_off, atom, edge_off, edges, edge_off, np.array([2, 0])).tolist() == [False]
    elements, charges, hydrogens, bonds = _read_graphs(
        np.array([0, -1]), 4, rows, np.array([3]), atom_off, atom, atom_off, np.array([1, 2, 0]),
        edge_off, edges, rows, supported, edge_off, order,
    )
    formula = np.array([formula_vector(parse_formula(CalcMolFormula(mol)))])
    assert np.array_equal(elements[:1], _formula_slots(formula, 4))
    assert charges[0].tolist() == [2, 3, 2, 0]
    assert hydrogens[0].tolist() == [1, 3, 0, 0]
    assert bonds[0].tolist() == [[0, 1, 2, 0], [1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]]
    assert not elements[1].any() and not bonds[1].any()
