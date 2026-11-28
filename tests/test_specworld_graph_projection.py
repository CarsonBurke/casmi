from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from casmi.specworld import graph_projection
from casmi.specworld.generator import _formula_slots
from casmi.specworld.graph_projection import project_graph, project_graph_result


def _logits(n, bonds, *, charge_labels=(), hydrogens=()):
    charge = np.full((n, 5), -8.0)
    charge[:, 2] = 8.0
    for i, label in charge_labels:
        charge[i, 2] = -8.0
        charge[i, label] = 8.0
    h = np.zeros((n, 5))
    for i, count in hydrogens:
        h[i, count] = 1.0
    edge = np.full((n, n, 5), -12.0)
    edge[..., 1] = 8.0
    for i, j, gain, order in bonds:
        edge[i, j, 0] = gain
        edge[i, j, order] = 12.0
        edge[j, i] = edge[i, j]
    return charge, h, edge


def test_direct_aromatic_predicted_hydrogen_is_certified():
    atoms, counts = _formula_slots("C4H5N")
    logits = _logits(5, [(i, (i + 1) % 5, 8.0, 4) for i in range(5)], hydrogens=[(4, 1)])
    result = project_graph_result(atoms, counts, *logits, budget_s=0)
    assert result.status == "direct"
    assert result.drawing[0] == "c1cc[nH]c1"


def test_projection_can_close_any_atom_pair_to_recover_exact_hydrogen():
    atoms, counts = _formula_slots("C6H12")
    logits = _logits(6, [(i, i + 1, 8.0, 1) for i in range(5)] + [(0, 5, -.2, 1)])
    with rdBase.BlockLogs():
        assert project_graph_result(atoms, counts, *logits, budget_s=0).status == "disabled"
        result = project_graph_result(atoms, counts, *logits, budget_s=.5)
    assert result.status == "projected"
    assert result.drawing[0] == "C1CCCCC1"
    assert len(result.drawing[1]) == len(result.drawing[2]) == 14


def test_projection_requires_global_connectivity_even_with_enough_edges():
    atoms, counts = _formula_slots("C6H12")
    bonds = [(i, j, 8.0, 1) for i, j in ((0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5))]
    # The two scored triangles meet the formula and local valences but no
    # molecule may contain them as separate components.
    logits = _logits(6, bonds)
    with rdBase.BlockLogs():
        assert project_graph_result(atoms, counts, *logits, budget_s=0).status == "disabled"
        result = project_graph_result(atoms, counts, *logits, budget_s=.5)
    assert result.status == "projected"
    assert "." not in result.drawing[0]
    assert rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(result.drawing[0])) == "C6H12"


def test_projection_allocates_an_integer_bond_order_for_the_formula():
    atoms, counts = _formula_slots("C2H4")
    logits = _logits(2, [(0, 1, 8.0, 1)])
    with rdBase.BlockLogs():
        result = project_graph_result(atoms, counts, *logits, budget_s=.5)
    assert result.status == "projected"
    assert result.drawing[0] == "C=C"


def test_projection_keeps_feasible_charge_and_exact_hydrogen():
    atoms, counts = _formula_slots("C2H8N")
    logits = _logits(3, [(0, 2, -1.0, 1), (1, 2, -1.0, 1)], charge_labels=[(2, 3)])
    with rdBase.BlockLogs():
        result = project_graph_result(atoms, counts, *logits, budget_s=.5)
    assert result.status == "projected"
    assert result.drawing[0] == "C[NH2+]C"


def test_projection_rejects_inconsistent_inventory_and_hydrogen_budget():
    atoms, counts = _formula_slots("C2H100")
    logits = _logits(2, [(0, 1, 8.0, 1)])
    assert project_graph_result(atoms, counts, *logits).status == "infeasible"
    assert project_graph(atoms, _formula_slots("C3H8")[1], *logits) == ("", "", "")
    with pytest.raises(ValueError, match="logits"):
        project_graph(atoms, counts, *logits[:2], logits[-1][:1])


def test_timeout_cannot_issue_a_solver_incumbent(monkeypatch):
    atoms, counts = _formula_slots("C2H4")
    logits = _logits(2, [(0, 1, 8.0, 1)])
    monkeypatch.setattr(graph_projection, "milp", lambda *args, **kwargs: SimpleNamespace(status=1, x=object()))
    result = project_graph_result(np.array(atoms), np.array(counts), *logits, budget_s=.5)
    assert result.status == "timeout"
    assert result.drawing == ("", "", "")
