import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELEMENT_MASSES, parse_adduct
from casmi.generate.delta import DIRECT, counts, formula_delta, graph_counts, planned, source_formulas
from casmi.generate.edit_beam import graph_refs, neighbours, parent_graph, shift_sites
from casmi.generate.switch import to_smiles


def test_formula_paths_include_sign_and_composed_routes():
    delta = formula_delta("C2H6", "C3H8O")
    assert {move.name for move in DIRECT[delta]} >= {"attach:methoxy"}
    assert "C2H4" in source_formulas("C2H6O", depth=2)
    assert "C2H4" not in source_formulas("C2H6O", depth=1)
    first = list(planned(formula_delta("C2H4", "C2H6O"), 2))
    assert {move.name for move in first} >= {"redox:reduce_CC", "attach:hydroxyl"}
    assert list(planned(formula_delta("C2H4", "C2H6O"), 1)) == []


def test_array_expansion_preserves_formula_and_can_exchange_substituents():
    parent = parent_graph("CCOC(C)=O")
    refs = graph_refs(["CCOC", "CCC"])
    target = counts("C3H8O")
    moves = list(neighbours(parent, target, 1, refs, np.zeros(len(parent)), limit=12))
    assert any(n.move == "exchange:acetyl:methyl" and to_smiles(n.graph) == "CCOC" for n in moves)
    for move in moves:
        assert graph_counts(move.graph) == target
        assert CalcMolFormula(Chem.MolFromSmiles(to_smiles(move.graph))) == "C3H8O"


def test_switch_expansion_stays_formula_exact():
    parent = parent_graph("CCCCO")
    moves = list(neighbours(parent, counts("C4H10O"), 1, graph_refs(["CCC(C)O"]), np.zeros(0), limit=8))
    assert any(n.move == "switch" for n in moves)
    assert all(graph_counts(n.graph) == counts("C4H10O") for n in moves)


def test_site_evidence_from_unambiguous_ion_shift():
    graph = parent_graph("CCO")
    adduct = parse_adduct("[M+H]+")
    # The OH side of the C-O bridge shifts while the ethyl side remains invariant.
    oxygen = adduct.ion_mz(float(np.asarray(counts("HO")) @ ELEMENT_MASSES))
    ethyl = adduct.ion_mz(float(np.asarray(counts("C2H5")) @ ELEMENT_MASSES))
    delta = float(np.asarray(counts("O")) @ ELEMENT_MASSES)
    donor = np.array([[oxygen, .5], [ethyl, .5]], np.float32)
    query = np.array(sorted([[oxygen + delta, .5], [ethyl, .5]]), np.float32)
    scores = shift_sites(graph, query, donor, 60, delta, adduct.name, adduct.name)
    assert scores[-1] > scores[0]
    assert not shift_sites(graph, query, donor, 60, delta, adduct.name, "[M+Na]+").any()


def test_search_rejects_graphs_outside_neutral_single_molecule_representation():
    assert parent_graph("CC.O") is None
    assert parent_graph("[13CH3]O") is None


def test_masked_rewrite_preserves_the_formula():
    from casmi.generate.edit_beam import masked_neighbours

    parent = parent_graph("CCCCCCCCCCC")
    rewrites = list(masked_neighbours(parent, [], limit=5))
    assert 0 < len(rewrites) <= 5
    assert all(graph_counts(p.graph) == graph_counts(parent) for p in rewrites)
