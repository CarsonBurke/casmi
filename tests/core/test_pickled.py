"""`casmi.structure.pickled` reads drawn graphs and fingerprints from RDKit's pickles equal to RDKit's own API, byte
for byte, and hands RDKit what it does not cover."""

import numpy as np
import pytest
from rdkit import Chem, RDLogger
from structure_cases import SMILES

from casmi.inverse.fingerprint import fingerprint_mol
from casmi.structure import pickled
from casmi.structure.graph import drawn_graph

RDLogger.DisableLog("rdApp.*")

# Features each RDKit rule this reader repeats turns on: charges and radicals, stereo bonds (skipped bytes), explicit
# hydrogens kept by the parse, 3-rings (a torsion path closes them), hypervalent and non-SP3 atoms whose pi
# electrons the atom-pair code reads, aromatic heteroatoms, disconnected parts, an atom with no bonds, molecules past
# 128 atoms (no drawn graph) and past 255 (4-byte atom indices in the pickle), and atom pairs past distance 30.
CASES = SMILES + [
    "C/C=C/C", "C/C=C\\C", "F/C=C/F", "C[C@H](N)C(=O)O", "C[C@@H]1CC[C@H](C)CC1", "[CH3]", "[CH2]C", "[O]", "[NH4+]",
    "[NH4+].[Cl-]", "[Na+].[O-]C(=O)C", "[O-][n+]1ccccc1", "N=[N+]=[N-]", "[C-]#[O+]", "F[P-](F)(F)(F)(F)F",
    "O=S(=O)(O)O", "CC1NC(C2CC2c2ccccc2)CC2CC[SH](=O)(C2)O1", "C=CC(CCC(C)CNS(=O)(=O)C1CC1)c1ccccc1",
    "C1CC1C1CC1", "C12CC1C2", "OCC(O)CO.OCC(O)CO", "[H][H]", "[H]/N=C/C", "c1ccc(cc1)[As](c1ccccc1)c1ccccc1",
    "c1cc[se]c1", "B(O)(O)c1ccccc1", "[I-].[K+]", "C" * 140, "CC(C)" * 50, "C1" + "C" * 298 + "1",
    "c1ccccc1" + "CC" * 150 + "O", "C1CCCCCCCCCCCCCCCCCCCCCCCCCCCCCC1", "O=C1C=CC(=O)C=C1", "[Fe+2].[Cl-].[Cl-]",
]
# The reader's fallbacks: an isotope, a mapped atom, a dummy atom, a dative bond
FALLBACKS = ["[13CH3]C(=O)O", "[2H]C([2H])([2H])O", "[CH3:1]C", "*C", "C[NH2]->[Fe]"]


def _assert_equal(mols):
    graphs, fps = pickled.records(mols)
    for mol, g, f in zip(mols, graphs, fps, strict=True):
        smiles = Chem.MolToSmiles(mol) if mol is not None else None
        for got, want in zip((*g, *f), (*drawn_graph(mol), *fingerprint_mol(mol)), strict=True):
            assert got.dtype == want.dtype and got.shape == want.shape, smiles
            assert got.tobytes() == want.tobytes(), smiles


def _status(mols):
    bins = [m.ToBinary() for m in mols]
    off = np.r_[0, np.cumsum([len(b) for b in bins])].astype(np.int64)
    return pickled._chunk(np.frombuffer(b"".join(bins), np.uint8), off, np.ones(len(mols), np.uint8), True)[0]


def test_records_equal_rdkits_on_drawn_structures():
    mols = [Chem.MolFromSmiles(s) for s in CASES]
    assert all(m is not None for m in mols)
    assert (_status(mols) == pickled.OK).all(), "the reader stopped covering a case (an RDKit upgrade?)"
    _assert_equal(mols)


def test_records_equal_rdkits_with_explicit_hydrogens():
    """Hydrogen atoms enter Morgan's invariants and the atom pairs, not the torsion paths."""
    mols = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in CASES[:60]]
    assert (_status(mols) == pickled.OK).all()
    _assert_equal(mols)


@pytest.mark.parametrize("smiles", FALLBACKS)
def test_what_the_reader_does_not_cover_is_made_by_rdkit(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert _status([mol]).tolist() == [pickled.FALLBACK]
    _assert_equal([mol, Chem.MolFromSmiles("CCO"), mol])


def test_an_atom_rdkit_rejects_is_rejected_by_rdkit():
    """An explicit valence below the atom's bonds and hydrogens (RDKit's numPiElectrons invariant): the reader
    hands it to RDKit, which raises as it would have."""
    mol = Chem.RWMol(Chem.MolFromSmiles("CC"))
    mol.GetAtomWithIdx(0).SetHybridization(Chem.HybridizationType.SP2)
    mol.GetAtomWithIdx(0).SetNumExplicitHs(2)  # the stored valences not recomputed
    mol = mol.GetMol()
    assert _status([mol]).tolist() == [pickled.FALLBACK]
    with pytest.raises(RuntimeError, match="explicit valence"):
        fingerprint_mol(mol)
    with pytest.raises(RuntimeError, match="explicit valence"):
        pickled.records([mol])


def test_unparsed_and_empty_molecules():
    mols = [None, Chem.MolFromSmiles(""), Chem.MolFromSmiles("CCO"), None]
    _assert_equal(mols)
    assert pickled.records([]) == (None, [])
    graphs, fps = pickled.records([None], drawn=False)
    assert graphs is None and [f.tolist() for f in fps[0]] == [[], []]


def test_graphs_are_made_only_where_asked():
    mols = [Chem.MolFromSmiles(s) for s in ("CCO", "[13CH3]O", "c1ccccc1")]
    graphs, fps = pickled.records(mols, drawn=[False, False, True])
    assert graphs[:2] == [None, None]
    for got, want in zip(graphs[2], drawn_graph(mols[2]), strict=True):
        assert got.tobytes() == want.tobytes()
    assert [f[0].tobytes() for f in fps] == [fingerprint_mol(m)[0].tobytes() for m in mols]


def test_another_rdkit_makes_every_record_with_rdkits_api(monkeypatch):
    """The reader repeats one RDKit's rules (`RDKIT_VERSION`): under another its pickles are not read at all."""
    mols = [Chem.MolFromSmiles(s) for s in CASES[:10]]
    monkeypatch.setattr(pickled.rdkit, "__version__", "0.0.0")
    monkeypatch.setattr(pickled, "_chunk", None)  # never called
    _assert_equal(mols)


def test_the_installed_rdkit_is_the_gated_one():
    """An RDKit upgrade turns the reader off (`RDKIT_VERSION`); this fails so the gate is rerun and it is moved."""
    import rdkit

    assert rdkit.__version__ == pickled.RDKIT_VERSION
