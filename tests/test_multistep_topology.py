from dataclasses import replace

from casmi.chem import formula_vector, parse_formula
from casmi.molstore import process_smiles
from scripts.multistep_tic.topology import native_two_cut, topology


def rows(formulas):
    return {tuple(f) for f in formulas.tolist()}


def formula(text):
    return tuple(formula_vector(parse_formula(text)))


def test_connected_third_cut_recovers_exact_native_formula_set():
    smiles = "CC(C)C(C)C"
    complete = process_smiles(smiles)
    capped = replace(process_smiles(smiles, max_k=2), status=1)
    two = rows(native_two_cut(complete))
    assert two == rows(native_two_cut(capped))
    assert not len(topology(capped, include_fallback=False)["three_cut"])
    missing = rows(topology(capped)["three_cut"])
    assert missing == rows(complete.formulas) - two
    assert missing


def test_unsaturated_six_ring_supports_rda_on_both_connected_sides():
    unsaturated = topology(process_smiles("C1=CCCCC1"))
    assert rows(unsaturated["rda_6ring"]) == {formula("C2H4"), formula("C4H6")}
    assert rows(unsaturated["rda_6ring"]) <= rows(unsaturated["ring_cleavage"])
    saturated = topology(process_smiles("C1CCCCC1"))
    assert len(saturated["ring_cleavage"]) > 0
    assert len(saturated["rda_6ring"]) == 0


def test_flavonoid_c_ring_rda_witness_accepts_aromatic_bond_encoding():
    luteolin = topology(process_smiles("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"))
    assert len(luteolin["rda_6ring"]) >= 2
    assert rows(luteolin["rda_6ring"]) <= rows(luteolin["ring_cleavage"])


def test_ester_and_glycosidic_motifs_require_local_bond_context():
    ester = topology(process_smiles("COC(=O)C"))
    assert formula("CH3O") in rows(ester["ester_cleavage"])
    acid = topology(process_smiles("CC(=O)O"))
    assert not len(acid["ester_cleavage"])
    sugar = topology(process_smiles("COC1OC(O)C(O)C(O)C1O"))
    assert formula("CH3O") in rows(sugar["glycosidic_cleavage"])
    ether = topology(process_smiles("COCCO"))
    assert not len(ether["glycosidic_cleavage"])
