"""Counterfactual specificity and exact chemistry on small drawings."""

import pytest
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery.frontier_ions import rooted
from scripts.discovery.np_structures import Candidate, place, rr
from scripts.discovery.np_structures_chem import composition, graph_keys, move_to
from scripts.discovery.np_structures_control import nominee, proposals


def graph(s):
    return drawn_graph(Chem.MolFromSmiles(s))


@pytest.mark.parametrize(
    "x,y,residue,source,dest,distance",
    [
        ("Oc1ccccc1C(=O)O", "O=C(O)c1ccc(O)cc1", "HO", "c", "c", 2),
        ("COc1cccc(C)c1O", "Oc1cccc(C)c1OC", "CH3", "O", "O", 3),
        ("COc1ccccc1Cl", "COc1ccc(Cl)cc1", "Cl", "c", "c", 2),
    ],
)
def test_one_end_move_witness(x, y, residue, source, dest, distance):
    a, b = graph(x), graph(y)
    assert composition(a[0]) == composition(b[0])
    assert rooted(a) & rooted(b)
    move = move_to(a, graph_keys(b)[0])
    assert (move.residue, move.source, move.destination, move.distance) == (residue, source, dest, distance)


def test_shape_and_skeleton_do_not_confuse_bond_orders_or_stereo():
    a, b = graph("C[C@H](O)C=C"), graph("C=CC(O)C")
    assert graph_keys(a) == graph_keys(b)
    c, d = graph("CC=CO"), graph("CCC=O")
    assert graph_keys(c)[0] != graph_keys(d)[0]
    assert graph_keys(c)[1] == graph_keys(d)[1]
    assert move_to(c, graph_keys(d)[0]) is None


def test_first_challenger_only_no_access_to_labels_or_lower_rivals():
    class Chemistry:
        formula = {"x": "A", "y": "B", "z": "A"}

        @staticmethod
        def one_end(a, b):
            return {a, b} == {"x", "z"}

    db = Candidate("a", "x", "db")
    first = Candidate("b", "y", "writer")
    lower = Candidate("c", "z", "edit")
    assert not proposals([db, first, lower], Chemistry())
    assert proposals([db, lower, first], Chemistry()) == {"formula": 1, "bridge": 1}
    assert nominee([lower, db]) is None
    assert nominee([db]) is None


def test_rank_cut_and_missing_are_distinct():
    order = [Candidate(str(i), "C", "db") for i in range(26)]
    assert place(order, "25") == 26 and place(order, "missing") is None
    assert rr(1) == 1 and rr(25) == 0.04
    assert rr(None) == rr(26) == 0
