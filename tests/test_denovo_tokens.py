import numpy as np
from rdkit import Chem

from casmi.denovo.tokens import random_smiles


def test_randomization_is_stateless_and_preserves_structure():
    mol = Chem.MolFromSmiles('CC(O)CC(=O)N')
    first = [random_smiles(mol, np.random.default_rng(i)) for i in range(20)]
    # Unrelated RDKit RNG calls cannot change a resumed sample.
    Chem.MolToSmiles(mol, doRandom=True)
    again = [random_smiles(mol, np.random.default_rng(i)) for i in range(20)]
    assert first == again
    assert len(set(first)) > 1
    assert {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in first} == {Chem.MolToSmiles(mol)}
