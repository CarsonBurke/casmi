import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.generate.switch import (
    FP_WORDS,
    Graph,
    apply_switch,
    expand,
    fingerprint,
    fp_tanimoto,
    from_smiles,
    skeleton_hash,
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
    rows, hashes, sims, _ = expand(seed.element, seed.hs, seed.bonds,
                                   fingerprint(target.element, target.hs, target.bonds)[None])
    hit = hashes == wl_hash(target.element, target.hs, target.bonds)
    assert hit.any()
    assert np.allclose(sims[hit], 1.0)
    assert sims.max() == 1.0


@pytest.mark.parametrize("smiles", ["CC(=O)Nc1ccc(O)cc1", "OC1OC(CO)C(O)C(O)C1O", "C#CCN", "CCN(CC)C(=O)c1ccccc1"])
def test_expand_matches_the_reference_switches(smiles):
    g = from_smiles(smiles)
    target = fingerprint(*(lambda t: (t.element, t.hs, t.bonds))(from_smiles("CCOC(=O)c1ccccc1N")))[None]
    rows, hashes, sims, skels = expand(g.element, g.hs, g.bonds, target)
    ref = switches(g.bonds, g.hs, units(g.bonds, g.hs))
    assert np.array_equal(rows, ref)
    for r, h, s, k in zip(rows, hashes, sims, skels, strict=True):
        ok, b, hh = apply_switch(g.bonds, g.hs, *r[3:])
        assert ok
        assert h == wl_hash(g.element, hh, b)
        assert s == fp_tanimoto(fingerprint(g.element, hh, b), target[0])
        assert k == skeleton_hash(g.element, hh, b)


def test_every_drawing_of_a_stereo_truth_is_on_its_skeleton_and_matched_by_key():
    """The graph search's prefilter: the truth drawn without stereo and its tautomers, including one RDKit's
    enumeration from the truth does not reach (guanosine's C5-H form), share the truth's skeleton hash, and the metric
    key then confirms them; a constitutional isomer is off the skeleton."""
    from casmi.chem import TruthMatch

    def sk(smiles):
        g = from_smiles(smiles)
        return skeleton_hash(g.element, g.hs, g.bonds)

    truth = "Nc1nc2c(ncn2[C@@H]2O[C@H](CO)[C@@H](O)[C@H]2O)c(=O)[nH]1"
    match = TruthMatch(truth)
    for same in ("Nc1nc2c(ncn2C2OC(CO)C(O)C2O)c(=O)[nH]1", "NC1=NC(=O)C2N=CN(C3OC(CO)C(O)C3O)C2=N1"):
        assert sk(same) == sk(truth) and match(same)
    assert sk("C[C@H](O)C(=O)c1ccccn1") == sk("CC(O)=C(O)c1ccccn1") != sk("OCCC(=O)c1ccccn1")
    g = from_smiles("CC(O)C(=O)c1ccccn1")
    rows, _, _, skels = expand(g.element, g.hs, g.bonds, np.zeros((0, FP_WORDS), np.uint64))
    want = [skeleton_hash(g.element, h, b) for _, b, h in (apply_switch(g.bonds, g.hs, *r[3:]) for r in rows)]
    np.testing.assert_array_equal(skels, np.array(want, np.uint64))
    assert (skels == sk("CC(O)C(=O)c1ccccn1")).any() and (skels != sk("CC(O)C(=O)c1ccccn1")).any()


def test_expand_skeletons_on_toy_graphs():
    """`expand`'s skeleton hash, against `skeleton_hash` of each applied switch: the parent's wherever a switch keeps
    every heavy-atom bond (enol to keto moves a hydrogen and two bond orders), and a fresh one where it makes or
    breaks a bond (propanol's re-pairings reach other skeletons)."""
    none = np.zeros((0, FP_WORDS), np.uint64)
    enol, keto = from_smiles("C=CO"), from_smiles("CC=O")
    parent = skeleton_hash(enol.element, enol.hs, enol.bonds)
    assert parent == skeleton_hash(keto.element, keto.hs, keto.bonds)
    rows, _, _, skels = expand(enol.element, enol.hs, enol.bonds, none)
    kept = 0
    for r, k in zip(rows, skels, strict=True):
        _, b, h = apply_switch(enol.bonds, enol.hs, *r[3:])
        assert k == skeleton_hash(enol.element, h, b)
        if np.array_equal(b > 0, enol.bonds > 0):
            assert k == parent
            kept += 1
    assert 0 < kept < len(rows)
    g = from_smiles("CCCO")
    rows, _, _, skels = expand(g.element, g.hs, g.bonds, none)
    want = [skeleton_hash(g.element, h, b) for _, b, h in (apply_switch(g.bonds, g.hs, *r[3:]) for r in rows)]
    np.testing.assert_array_equal(skels, np.array(want, np.uint64))
    assert len(set(skels.tolist())) > 1
