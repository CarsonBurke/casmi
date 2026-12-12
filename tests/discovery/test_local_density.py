import numpy as np
from rdkit import Chem

from casmi import chem
from casmi.inverse import local_density as d
from casmi.inverse import local_transduction as law
from casmi.structure.graph import drawn_graph
from scripts.discovery.rel_completion_raw_edits import inputs


def formula(text):
    return chem.formula_vector(chem.parse_formula(text)).astype(np.int16)


def graph(text):
    return law.code(*inputs(drawn_graph(Chem.MolFromSmiles(text))))


def test_formula_cut_keeps_both_equivalent_parents_and_uses_inverse_rules():
    rule = d.rules(np.stack([formula("C3H8"), formula("C6H6")]), np.stack([formula("C2H6")]))
    assert not rule[1].any()
    target = graph("CCC").astype(np.int32)
    ordered = np.asarray([law.digest(graph("CC"))], np.uint64)
    n, hit, op, rows = d.search(target, law.ALL[rule[0]], ordered)
    assert n == 3 and len(hit) == 3 and np.all(hit == 0)
    assert list(law.RULES[op, 0]).count(law.ADD) == 2
    assert list(law.RULES[op, 0]).count(law.INSERT) == 1
    assert all(np.array_equal(x[: x[-1]], graph("CC")) for x in rows)


def test_role_specific_witnesses_dedup_symmetry_and_count_outside_parents():
    result = d.counts(
        np.array([0, 0, 0, 0, 1]),
        np.array([4, 4, 4, 8, 1]),
        np.array([1, 1, 2, 1, 9]),
        np.array([2, 4, 4, 5]),
        np.array([0, 0, 1, 2]),
        (np.array([0, 4]), [np.array([4]), np.array([], int)]),
        np.array([[2, 8], [4, 4]]),
        np.arange(10) == 4,
    )
    assert result.tolist() == [[0, 1, 0, 1, 1], [1, 2, 1, 2, 1], [1, 1, 0, 1, 0], [0, 0, 0, 0, 0]]


def test_probe_has_stable_ties_and_preserves_fully_empty_owner():
    rank = d.probe(np.array([0, 2, 2, 4, 5]), np.array([1, 1, -np.inf, 2, -np.inf]), width=1)
    assert rank.tolist() == [0, 3]
