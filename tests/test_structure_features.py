import numpy as np
import pytest
from rdkit import Chem
from structure_cases import SMILES

from casmi.e2s.graphs import graph_mol, mol_tensors
from casmi.molstore import atom_features, bond_features
from casmi.structure.features import batch_features, features


def _derived(smiles: str):
    t = mol_tensors(graph_mol(smiles))
    i, j = np.nonzero(np.triu(t.bonds))
    kind = t.bonds[i, j]
    return features(t.element.astype(np.int64), t.hs.astype(np.int64), t.charge.astype(np.int64), i.astype(np.int64),
                    j.astype(np.int64), kind.astype(np.int64)), (i, j)


@pytest.mark.parametrize("smiles", SMILES)
def test_features_match_rdkit(smiles):
    mol = Chem.MolFromSmiles(smiles)
    (atoms, bonds, flags), (i, j) = _derived(smiles)
    assert flags == 0
    np.testing.assert_array_equal(atoms, atom_features(mol))
    ends, feats = bond_features(mol)
    order = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(ends.tolist())}
    np.testing.assert_array_equal(bonds, feats[[order[(a, b)] for a, b in zip(i.tolist(), j.tolist(), strict=True)]])


def test_batch_matches_single():
    rows = []
    for s in SMILES[:6]:
        t = mol_tensors(graph_mol(s))
        i, j = np.nonzero(np.triu(t.bonds))
        rows.append((np.stack([t.element, t.hs, t.charge], 1).astype(np.int8),
                     np.stack([i, j, t.bonds[i, j]], 1).astype(np.uint8)))
    atom = np.concatenate([a for a, _ in rows])
    bond = np.concatenate([b for _, b in rows])
    atom_off = np.r_[0, np.cumsum([len(a) for a, _ in rows])]
    bond_off = np.r_[0, np.cumsum([len(b) for _, b in rows])]
    pick = np.array([4, 0, 2], np.int64)
    fa, na, fb, nb, flags = batch_features(atom, atom_off, bond, bond_off, pick)
    for t, r in enumerate(pick.tolist()):
        (a, b, _), _ = _derived(SMILES[r])
        np.testing.assert_array_equal(fa[na[t]:na[t + 1]], a)
        np.testing.assert_array_equal(fb[nb[t]:nb[t + 1]], b)
    assert not flags.any()
