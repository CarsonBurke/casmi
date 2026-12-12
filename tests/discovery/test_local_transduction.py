import numpy as np
import pytest
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.inverse import completion_raw_export as export
from casmi.inverse import local_transduction as lt
from casmi.structure.graph import drawn_graph
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery.rel_completion_raw_edits import inputs


def graph(text):
    return inputs(drawn_graph(Chem.MolFromSmiles(text)))


def vector(labels):
    formula = np.bincount(ELEMENT_OF[labels & 255], minlength=len(ELEMENTS))
    formula[ELEMENT_INDEX["H"]] += ((labels >> 13) & 31).sum()
    return formula


def pick(source, dest, operation):
    target = lt.code(*dest)
    rows, addresses, moves = lt.products(*source, lt.ALL)
    ids = np.flatnonzero((addresses == lt.digest(target)) & (lt.RULES[moves[:, 0], 0] == operation))
    assert len(ids)
    i = ids[0]
    assert np.array_equal(target, rows[i, : rows[i, -1]])
    move = tuple(moves[i])
    labels, bonds, kinds = lt.materialize(*source, move)
    assert np.array_equal(lt.code(labels, bonds, kinds), target)
    assert np.array_equal(vector(labels) - vector(source[0]), lt.DELTA[move[0]])
    assert np.array_equal(np.sort(labels), np.sort(dest[0]))
    assert export.spell(export.key(target))
    return move[0]


@pytest.mark.parametrize(
    ("lhs", "rhs", "operation"),
    [
        ("CCC", "CC(C)O", lt.ADD),
        ("CCC", "CC(=O)C", lt.ADD),
        ("C1CCC1", "C1COCC1", lt.INSERT),
        ("CCCC", "CCOC", lt.REPLACE),
        ("c1ccccc1", "c1ccncc1", lt.REPLACE),
        ("CC=O", "CCO", lt.REDUCE),
        ("CCCO", "C1CCO1", lt.CLOSE),
        ("CC1CC1CC", "C1CC2CC2C1", lt.CLOSE),
    ],
)
def test_product_and_inverse(lhs, rhs, operation):
    a, b = graph(lhs), graph(rhs)
    k = pick(a, b, operation)
    assert pick(b, a, lt.RULES[k ^ 1, 0]) == k ^ 1


def test_rule_pair_symmetry_no_cross_component_or_dangling_bonds():
    assert np.array_equal(lt.DELTA[::2], -lt.DELTA[1::2])
    assert np.all(lt.MASS != 0)
    assert not len(lt.products(*graph("CC.CC"), lt.ALL)[1])
    for text, denied in [("CCC", lt.OPEN), ("C1CC1", lt.CONTRACT), ("CC", lt.CLOSE)]:
        assert not len(lt.products(*graph(text), lt.ALL[lt.RULES[:, 0] == denied])[1])


def test_all_products_conserve_formula_and_survive_permutation():
    src = graph("O=C1NC(c2ccccc2)CO1")
    rows, addresses, moves = lt.products(*src, lt.ALL)
    n = len(src[0])
    reverse = (src[0][::-1].copy(), n - 1 - src[1], src[2])
    transformed = lt.products(*reverse, lt.ALL)[1]
    assert np.array_equal(np.sort(addresses), np.sort(transformed))
    for row, move in zip(rows, moves, strict=True):
        assert np.array_equal(vector(row[1 : 1 + row[0]]) - vector(src[0]), lt.DELTA[move[0]])
