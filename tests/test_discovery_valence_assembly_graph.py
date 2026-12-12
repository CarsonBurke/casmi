import numpy as np
import pytest
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery import inverse_writer_bits
from scripts.discovery import valence_assembly as va
from scripts.discovery import valence_assembly_graph as g


def packed(cases):
    return np.concatenate(cases), np.r_[0, np.cumsum([len(c) for c in cases])]


def cells(s):
    return sorted(
        [c for c, _ in va.decompose(*drawn_graph(Chem.MolFromSmiles(s)))[2]],
        key=lambda c: -int((c[1 : 1 + c[0]] >> 20).sum()),
    )


def identity(p):
    return g.exact(*p).tobytes()


@pytest.mark.parametrize("input_", ["CCO", "CC(C)O", "Cc1ccc(O)cc1"])
def test_join_and_capping(input_):
    c = cells(input_)
    args = packed(c)
    d = len(c) - 1
    recipe = np.array([0, 1, 2, 3 if d == 3 else -1])
    molecule = g.assemble(*args, recipe)
    assert len(molecule[0]) == sum(x[0] for x in c)
    tert = identity(molecule)
    recipe[[1, 2]] = recipe[[2, 1]]
    assert identity(g.assemble(*args, recipe)) == tert
    recipe[1:] = 1
    recipe[-1] = 1 if d == 3 else -1
    methyl = next(i for i, t in enumerate(c) if t[0] == 1 and t[1] == g.METHYL + va.io.PORT)
    recipe[1 : d + 1] = methyl
    assert identity(g.assemble(*args, recipe)) == identity(g.cap(c[0]))
    bits = g.project_caps(*args, np.array([0]))
    assert bits.shape == (1, 1152) and bits.any()


def test_direct_and_incorrect_arity():
    keys = cells("CO")
    x = g.assemble(*packed(keys), np.array([-1, 1, 0, -1]))
    assert identity(x) == identity(inverse_writer_bits.stitch(*keys))
    with pytest.raises(ValueError, match="center port"):
        g.assemble(*packed(keys), np.array([0, 1, 0, -1]))


def test_regioisomers_are_distinct():
    c = cells("Cc1cccc(O)c1N")
    identities = [
        identity(g.assemble(*packed(c), np.array([0, *p]))) for p in ((1, 2, 3), (3, 1, 2), (2, 3, 1))
    ]
    assert len(set(identities)) == 3
