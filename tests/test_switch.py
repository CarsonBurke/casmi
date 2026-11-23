import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.generate.switch import (
    Graph,
    apply_switch,
    expand,
    fingerprint,
    fp_tanimoto,
    from_smiles,
    switches,
    to_smiles,
    units,
    wl_hash,
)


def canon(s: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def products(smiles: str) -> set[str]:
    g = from_smiles(smiles)
    out = set()
    for row in switches(g.bonds, g.hs, units(g.bonds, g.hs)):
        ok, b, h = apply_switch(g.bonds, g.hs, *row[3:])
        assert ok
        s = to_smiles(Graph(g.element, h, b))
        if s is not None:
            out.add(s)
    return out


@pytest.mark.parametrize("smiles", ["CCCCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "OC1OC(CO)C(O)C(O)C1O", "C#CCN"])
def test_round_trip_and_formula_preserved(smiles):
    g = from_smiles(smiles)
    assert to_smiles(g) == canon(smiles)
    formula = CalcMolFormula(Chem.MolFromSmiles(smiles))
    ps = products(smiles)
    assert ps
    assert all(CalcMolFormula(Chem.MolFromSmiles(p)) == formula for p in ps)
    assert len(ps - {canon(smiles)}) > 0  # a symmetric re-pairing can return the seed itself; the search drops it


def test_one_switch_moves_a_hydroxyl_and_shifts_hydrogen():
    ps = products("CCCCO")
    assert canon("CCC(C)O") in ps  # O re-attached: (C4-O, C3-H) -> (C3-O, C4-H)
    assert canon("CCCOC") in ps  # ether: (C4-O... ) ring-free re-pairing
    assert canon("C=CCC.O") not in ps  # disconnected products are refused


def test_hydrogen_units_never_pair():
    g = from_smiles("CC")
    rows = switches(g.bonds, g.hs, units(g.bonds, g.hs))
    # ethane: the only units are hydrogens and one C-C bond whose endpoints coincide with every H unit's atom
    assert len(rows) == 0


def test_wl_hash_is_permutation_invariant():
    g = from_smiles("CC(=O)Nc1ccc(O)cc1")
    rng = np.random.default_rng(0)
    for _ in range(5):
        p = rng.permutation(len(g))
        assert wl_hash(g.element[p], g.hs[p], g.bonds[np.ix_(p, p)]) == wl_hash(g.element, g.hs, g.bonds)
    other = from_smiles("CC(=O)Nc1cccc(O)c1")
    assert wl_hash(other.element, other.hs, other.bonds) != wl_hash(g.element, g.hs, g.bonds)


def test_wl_hash_and_fingerprint_ignore_kekule_form():
    g = from_smiles("Cc1ccccc1O")
    # the other Kekulé form: swap every ring bond order
    ring = [(i, j) for i in range(len(g)) for j in range(i + 1, len(g)) if g.bonds[i, j] and
            Chem.MolFromSmiles("Cc1ccccc1O").GetBondBetweenAtoms(i, j).GetIsAromatic()]
    b = g.bonds.copy()
    for i, j in ring:
        b[i, j] = b[j, i] = 3 - b[i, j]
    assert to_smiles(Graph(g.element, g.hs, b)) == to_smiles(g)
    assert wl_hash(g.element, g.hs, b) == wl_hash(g.element, g.hs, g.bonds)
    assert fp_tanimoto(fingerprint(g.element, g.hs, b), fingerprint(g.element, g.hs, g.bonds)) == 1.0


def test_expand_finds_a_one_switch_target():
    seed, target = from_smiles("CCCCO"), from_smiles("CCC(C)O")
    # same atom order (C C C C O) in both, so the target is a graph on the seed's atoms
    rows, hashes, sims = expand(seed.element, seed.hs, seed.bonds,
                                fingerprint(target.element, target.hs, target.bonds)[None])
    hit = hashes == wl_hash(target.element, target.hs, target.bonds)
    assert hit.any()
    assert np.allclose(sims[hit], 1.0)
    assert sims.max() == 1.0


@pytest.mark.parametrize("smiles", ["CC(=O)Nc1ccc(O)cc1", "OC1OC(CO)C(O)C(O)C1O", "C#CCN", "CCN(CC)C(=O)c1ccccc1"])
def test_expand_matches_the_reference_switches(smiles):
    g = from_smiles(smiles)
    target = fingerprint(*(lambda t: (t.element, t.hs, t.bonds))(from_smiles("CCOC(=O)c1ccccc1N")))[None]
    rows, hashes, sims = expand(g.element, g.hs, g.bonds, target)
    ref = switches(g.bonds, g.hs, units(g.bonds, g.hs))
    assert np.array_equal(rows, ref)
    for r, h, s in zip(rows, hashes, sims, strict=True):
        ok, b, hh = apply_switch(g.bonds, g.hs, *r[3:])
        assert ok
        assert h == wl_hash(g.element, hh, b)
        assert s == fp_tanimoto(fingerprint(g.element, hh, b), target[0])


def test_a_stereo_truth_is_a_candidate_of_its_stereo_free_graph_and_its_tautomers():
    """The graph search's prefilter: a product's hash is the truth's where it is the truth drawn without stereo or
    as one of its tautomers (`truth_hashes`), and the metric key then confirms it."""
    from casmi.chem import TruthMatch
    from casmi.generate.switch import truth_hashes

    def h(smiles):
        g = from_smiles(smiles)
        return wl_hash(g.element, g.hs, g.bonds)

    match = TruthMatch("C[C@H](O)C(=O)c1ccccn1")
    th = truth_hashes(match)
    assert h("CC(O)C(=O)c1ccccn1") in th and match(to_smiles(from_smiles("CC(O)C(=O)c1ccccn1")))
    assert h("CC(O)=C(O)c1ccccn1") in th and match("CC(O)=C(O)c1ccccn1")  # the enol: a tautomer
    assert h("OCCC(=O)c1ccccn1") not in th
