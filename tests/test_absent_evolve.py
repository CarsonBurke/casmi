"""Small structures with explicit witnesses for exact connected joins."""

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.absent import evolve
from casmi.chem import PROTON, metric_key
from casmi.generate.delta import counts


def _parents(*drawings: str) -> list[evolve.Parent]:
    return [evolve.Parent(s, metric_key(s), .8, evolve._build_wire(s)) for s in drawings]


def _checked(rows, formula):
    assert len({r.smiles for r in rows}) == len(rows)
    for row in rows:
        molecule = Chem.MolFromSmiles(row.smiles)
        assert molecule is not None and len(Chem.GetMolFrags(molecule)) == 1
        assert CalcMolFormula(molecule) == formula
        assert len(set(row.parents)) == len(row.parents)


def test_complementary_pieces_from_different_formula_parents():
    parents = _parents("CCOC", "CCCC")
    rows = evolve.propose(parents, "C5H12O", [], limit=12, three_parent=False)
    assert "CCCOCC" in {row.smiles for row in rows}
    assert len(rows) <= 12 and {row.kind for row in rows} == {"cross2"}
    _checked(rows, "C5H12O")
    assert "CCCOCC" not in {row.smiles for row in evolve.propose(parents, "C5H12O", [], seen=["CCCOCC"])}


def test_three_distinct_founders_reassemble_a_two_port_core():
    parents = _parents("COCOC", "CCCBr", "CN")
    rows = evolve.propose(parents, "C4H11N", [], limit=48)
    assert any(row.kind == "cross3" and row.smiles == "CCCCN" for row in rows)
    _checked(rows, "C4H11N")


def test_parent_metric_aliases_are_one_founder():
    parents = _parents("CCOC", "COCC")
    assert parents[0].key == parents[1].key
    assert evolve.propose(parents, "C4H10O", []) == []


def test_protonated_cut_mass_strength_reuses_the_formula():
    propyl = evolve._encode_formula(counts("C3H7"))
    mass = evolve._mass(propyl)
    peaks = np.array([[mass + PROTON, .25], [mass + PROTON + 5, .75]])
    evidence = evolve._Evidence([("[M+H]+", peaks)])
    assert evidence.support(propyl) == .5
    assert evidence.support(propyl) == .5
    assert len(evidence.seen) == 1
    assert evolve._Evidence([("[2M+H]+", peaks)]).support(propyl) == 0.0


def test_parent_wire_cache_keeps_unsupported_rows_and_deduplicates_builds(monkeypatch):
    cache = evolve.prepare_parents(["CCC", "CCC", "[NH4+]"], workers=1)
    assert set(cache) == {"CCC", "[NH4+]"}
    assert cache["CCC"] is not None and cache["[NH4+]"] is None

    def reject(_):
        raise AssertionError("cached drawing decomposed again")

    monkeypatch.setattr(evolve, "_build_many", reject)
    assert evolve.prepare_parents(["[NH4+]", "CCC"], workers=1) == cache


def test_heap_returns_cartesian_and_symmetric_pairs_in_priority_order():
    groups = [[evolve._Piece(i, 1, (0,), (1,), s)] for i, s in enumerate((1.0, .8, .3))]
    rows = list(evolve._pair_stream(groups, groups, True))
    assert {(a[0].owner, b[0].owner) for _, a, b, _ in rows} == {
        (0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)
    }
    assert [row[0] for row in rows] == sorted((row[0] for row in rows), reverse=True)
