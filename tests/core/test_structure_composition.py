import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.core.structure.inchi import METAL
from casmi.core.structure.composition import UNKNOWN_RINGS, composition_rings

READ = [
    "CC", "C1CC1", "C%(10)CC%10", "C%12CC%12", "c1ccccc1O", "OC(=O)c1ccccc1", "Clc1ccc(Br)cc1I", "FC(F)(F)S(=O)(=O)N",
    "[nH]1cccc1", "[se]1cccc1", "[as]1cccc1", "[13CH3]C(=O)O", "[O-]C(=O)C.[NH4+]", "C[N+](C)(C)C.[Cl-]",
    "B1OB(O1)C", "[Si](C)(C)(C)C", "CS(=O)c1ccc2[nH]c(=O)[nH]c2c1", "C1CC2CCC1C2", "C12C3C4C1C5C2C3C45",
    "O=C1NC(=O)C(=C1)c1ccccc1", "C/C=C/C(=O)O", "C[C@H](N)C(=O)O", "c1ccc2c(c1)oc1ccccc12", "P(=O)(O)(O)O",
]
UNKNOWN = ["[2H]C", "CC(=O)O[Na]", "[O-]C(=O)C.[Na+]", "*C", "C1.C1", "[Sc]", "[H]C([H])([H])[H]"]


def rdkit_rings(smiles: str) -> int:
    m = Chem.MolFromSmiles(smiles, sanitize=False)
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() != 1]
    kept = [b for b in m.GetBonds() if all(a.GetAtomicNum() != 1 and not METAL[a.GetAtomicNum()]
                                           for a in (b.GetBeginAtom(), b.GetEndAtom()))]
    parent = {i: i for i in heavy}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for b in kept:
        parent[find(b.GetBeginAtomIdx())] = find(b.GetEndAtomIdx())
    return len(kept) - len(heavy) + len({find(i) for i in heavy})


def rdkit_composition(smiles: str) -> tuple:
    m = Chem.MolFromSmiles(smiles, sanitize=False)
    return tuple(sorted((a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() != 1)))


def test_reads_composition_and_rings_as_rdkit_does():
    comp, rings = composition_rings(pl.Series(READ + UNKNOWN))
    assert (comp != 0).all()
    assert (rings[:len(READ)] == [rdkit_rings(s) for s in READ]).all()
    assert (rings[len(READ):] == UNKNOWN_RINGS).all()
    by = {}
    for s, c in zip(READ + UNKNOWN, comp.tolist(), strict=True):
        by.setdefault(rdkit_composition(s), set()).add(c)
    assert all(len(v) == 1 for v in by.values())
    assert len({next(iter(v)) for v in by.values()}) == len(by)


@pytest.mark.parametrize("spellings", [
    ["OC(=O)c1ccccc1", "C1=CC=CC=C1C(O)=O", "[O-]C(=O)c1ccccc1", "O=C(O)C1=CC=CC=C1"],
    ["Oc1ccccn1", "O=c1cccc[nH]1", "O=C1C=CC=CN1"],
    ["C%(10)CC%10", "C1CC1", "C2CC2"],
    ["CC(=O)O[Na]", "CC(=O)[O-].[Na+]"],
])
def test_every_spelling_of_one_skeleton_reads_alike(spellings):
    comp, rings = composition_rings(pl.Series(spellings))
    assert len(set(comp.tolist())) == 1
    assert len(set(rings.tolist())) == 1


def test_text_it_cannot_read_is_unknown():
    comp, rings = composition_rings(pl.Series(["C~C", "[si]1cccc1", "C1CC", "CHC", "[Xx]", None]))
    assert (comp == 0).all() and (rings == UNKNOWN_RINGS).all()


def test_reads_a_sliced_series():
    s = pl.Series(["C", "CC", "C1CC1"]).slice(1, 2)
    comp, rings = composition_rings(s)
    assert rings.tolist() == [0, 1] and comp[0] != comp[1] and comp.dtype == np.uint64
