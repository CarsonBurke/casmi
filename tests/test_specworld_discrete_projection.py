import numpy as np
import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from casmi.specworld.discrete_projection import discrete_graph_readout
from casmi.specworld.generator import _formula_slots


def _scores(n, bonds, charges=()):
    charge = np.full((n, 5), -8., dtype=np.float32)
    charge[:, 2] = 8.
    for i, label in charges:
        charge[i, 2], charge[i, label] = -8., 8.
    orders = np.full((n, n, 4), -12., dtype=np.float32)
    orders[..., 0] = 0.
    for i, j, val, order in bonds:
        orders[i, j, order] = orders[j, i, order] = val
    return charge, orders


def _molecule_formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert len(Chem.GetMolFrags(mol)) == 1
    return rdMolDescriptors.CalcMolFormula(mol)


def test_direct_kekule_ring_reuses_the_certified_drawing():
    atoms, counts = _formula_slots("C6H6")
    logits = _scores(6, [(i, (i + 1) % 6, 8., 1 + i % 2) for i in range(6)])
    out = discrete_graph_readout(np.array(atoms), np.array(counts), *logits)
    assert out.status == "direct"
    assert out.raw_status == "valid"
    assert out.raw == out.projected
    assert out.projected[0] == "c1ccccc1"
    assert out.raw_ms >= 0 and out.projection_ms == 0


def test_projection_can_close_arbitrary_pairs():
    atoms, counts = _formula_slots("C6H12")
    scores = _scores(6, [(i, i + 1, 8., 1) for i in range(5)] + [(0, 5, -.2, 1)])
    with rdBase.BlockLogs():
        raw = discrete_graph_readout(atoms, counts, *scores, project=False)
        out = discrete_graph_readout(atoms, counts, *scores)
    assert raw.status == "disabled"
    assert raw.raw_status == "chemistry_failed"
    assert not raw.raw[2]
    assert out.status == "projected"
    assert out.projected[0] == "C1CCCCC1"


def test_projection_connects_separate_exact_formula_components():
    atoms, counts = _formula_slots("C6H12")
    triangles = ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5))
    scores = _scores(6, [(i, j, 8., 1) for i, j in triangles])
    out = discrete_graph_readout(atoms, counts, *scores)
    assert not out.raw[2] and out.status == "projected"
    assert out.raw_status == "disconnected"
    assert _molecule_formula(out.projected[0]) == "C6H12"


def test_tree_keeps_spare_valence_to_connect_the_remaining_components():
    atoms, counts = _formula_slots("C2Cl6")
    # Unconstrained Kruskal would prefer terminal-terminal bonds and also
    # saturate carbon 0 before adding the necessary C–C bridge.
    scores = _scores(8, [(i, j, 9., 1) for i in range(2, 8) for j in range(i + 1, 8)]
                     + [(0, i, 8., 1) for i in range(2, 8)])
    with rdBase.BlockLogs():
        out = discrete_graph_readout(atoms, counts, *scores)
    assert out.status == "projected"
    assert _molecule_formula(out.projected[0]) == "C2Cl6"


def test_projection_reroutes_a_tree_when_only_one_atom_has_spare_capacity():
    atoms, counts = _formula_slots("CO2")
    scores = _scores(3, [(1, 2, 8., 1), (0, 1, 7., 1)])
    with rdBase.BlockLogs():
        out = discrete_graph_readout(atoms, counts, *scores)
    assert out.status == "projected"
    assert out.projected[0] == "O=C=O"


def test_projection_uses_hypervalent_states_when_the_formula_requires_them():
    atoms, counts = _formula_slots("F6S")
    scores = _scores(7, [])
    out = discrete_graph_readout(atoms, counts, *scores)
    assert out.status == "projected"
    assert _molecule_formula(out.projected[0]) == "F6S"


def test_projection_preserves_formal_charge_and_exact_hydrogen():
    atoms, counts = _formula_slots("C2H8N")
    scores = _scores(3, [(0, 2, -.3, 1), (1, 2, -.3, 1)], charges=[(2, 3)])
    out = discrete_graph_readout(atoms, counts, *scores)
    assert out.status == "projected"
    assert out.projected[0] == "C[NH2+]C"
    assert _molecule_formula(out.projected[0]) == "C2H8N+"


def test_single_atom_infeasibility_and_invalid_inputs():
    atoms, counts = _formula_slots("CH4")
    scores = _scores(1, [])
    assert discrete_graph_readout(atoms, counts, *scores).status == "direct"
    infeasible = discrete_graph_readout(atoms, _formula_slots("CH2")[1], *scores)
    assert infeasible.status == "projection_failed"
    assert infeasible.projection_failure == "capacity_or_connectivity"
    invalid = discrete_graph_readout(atoms, _formula_slots("C2H6")[1], *scores)
    assert invalid.status == "unsupported"
    assert invalid.raw_status == "unsupported"
    assert discrete_graph_readout(atoms, counts, scores[0], np.full_like(scores[1], np.nan)).status == "unsupported"
    with pytest.raises(ValueError, match="logits"):
        discrete_graph_readout(atoms, counts, scores[0], scores[1][..., :3])
