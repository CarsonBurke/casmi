"""Round-trip a representative alphabet and reject neighbouring peptide topologies."""

import sys
from pathlib import Path

from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/toys"))
from peptide_grammar import BLOCKS, alternatives, recognize, write_sequence

from casmi.molstore import atom_features, bond_features


def read(smiles):
    mol = Chem.MolFromSmiles(smiles)
    ends, bonds = bond_features(mol)
    return recognize(atom_features(mol), ends, bonds[:, 0])


def test_directions_isomers_and_ring_residues():
    for residue in BLOCKS:
        for seq in [residue + "P", "P" + residue + "W", "K" + residue + "ID"]:
            assert read(write_sequence(seq)) == seq
    assert {"IL", "LL", "LI", "II"} <= set(alternatives("C12H24N2O3"))


def test_disallow_modified_termini_sidechain_linkage_and_cycles():
    for s in ["NCC(=O)NC(=O)C", "NC(CCC(=O)NCC(=O)O)C(=O)O", "O=C1NCC(=O)NC1", "NCC(=O)NCC(=O)OC"]:
        assert read(s) is None


def test_formula_only_spectrum_changes_exact_order():
    import numpy as np
    from peptide_model import GENERIC, N_FEATURES, features, fit, metrics, paths

    layout = paths("C5H10N2O3")
    assert layout.names == ["AG", "GA"]
    x, complete = features("C5H10N2O3", [(np.array([72.04439, 76.03930]), np.array([1.0, 0.8]))])
    assert x[0, 0] == 1 and x[1, 0] == 0
    assert x[0, 1] == 0.8 and x[1, 1] == 0
    assert x[0, 9] == 0.8
    assert complete.tolist() == [True, False]
    _, split = features("C5H10N2O3", [(np.array([72.04439]), np.ones(1)), (np.array([76.03930]), np.ones(1))])
    assert not split.any()
    weights, check = fit([x, x[::-1]], np.array([0, 1]), np.arange(GENERIC))
    assert weights.shape == (N_FEATURES,) and check["gradient"] < 1e-5
    assert metrics(x @ weights, 0) == (1.0, 1.0, 1.0)
    t, rr, r25 = metrics(np.zeros(50), 30)
    assert t == 0.02 and 0 < rr < 0.1 and r25 == 0.5
