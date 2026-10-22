from dataclasses import replace

import pytest
import torch
from rdkit import Chem

from casmi.denovo.diffms_inputs import (
    ATOM_DECODER,
    DiffMSInputConfig,
    FormulaGraph,
    UnsupportedFormula,
    formula_graph,
    pyg_batch,
)


def test_formula_only_nodes_match_native_heavy_atom_inventory():
    graph = formula_graph('query', 'C2H6O')
    assert isinstance(graph, FormulaGraph)
    assert graph.hydrogen_count == 6
    assert graph.x.sum(0).tolist() == [2, 1, 0, 0, 0, 0, 0, 0]
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_attr.shape == (0, 5)
    assert not hasattr(graph, 'inchi')
    assert not hasattr(graph, 'y')


def test_native_implicit_hydrogens_match_rdkit_graph_featurizer():
    graph = formula_graph('query', 'C2H6O')
    for smiles in ('CCO', 'COC'):
        mol = Chem.MolFromSmiles(smiles)
        counts = [sum(atom.GetSymbol() == symbol for atom in mol.GetAtoms()) for symbol in ATOM_DECODER]
        assert graph.x.sum(0).tolist() == counts
    # Adding hydrogens produces a different representation, not native parity.
    assert Chem.AddHs(Chem.MolFromSmiles('CCO')).GetNumAtoms() != graph.x.shape[0]
    with pytest.raises(ValueError, match='hydrogen_mode'):
        formula_graph('query', 'C2H6O', replace(DiffMSInputConfig(), hydrogen_mode='explicit'))


@pytest.mark.parametrize('formula,reason', [('C2H5Br', 'unsupported_elements:Br'),
                                            ('CH3I', 'unsupported_elements:I'),
                                            ('H2', 'no_heavy_atoms'),
                                            ('C2H6O+', 'invalid_or_non_neutral_formula'),
                                            ('C0H2', 'invalid_or_non_neutral_formula'),
                                            ('', 'invalid_or_non_neutral_formula')])
def test_unsupported_queries_remain_explicit(formula, reason):
    assert formula_graph('q', formula) == UnsupportedFormula('q', formula, reason)


def test_channel_order_and_runtime_bridge_are_checked():
    graph = formula_graph('q', 'C2H7NOPSClF')
    assert graph.x.sum(0).tolist() == [2, 1, 1, 1, 1, 1, 1, 0]
    for field, bad_value in [('atom_decoder', tuple(reversed(ATOM_DECODER))), ('denoise_nodes', True),
                             ('decoder_condition_dim', 4096), ('edge_output_dim', 4), ('revision', 'other')]:
        with pytest.raises(ValueError, match=field):
            formula_graph('q', 'CH4', replace(DiffMSInputConfig(), **{field: bad_value}))


def test_labelled_bonds_cannot_enter_runtime_boundary():
    graph = formula_graph('q', 'C2H6O')
    contaminated = replace(graph, edge_index=torch.tensor([[0, 1], [1, 0]]), edge_attr=torch.ones((2, 5)))
    with pytest.raises(ValueError, match='formula-only'):
        pyg_batch([contaminated], torch.zeros(1, 2048))
    contaminated = replace(graph, x=torch.ones(3, 8))
    with pytest.raises(ValueError, match='formula-only'):
        pyg_batch([contaminated], torch.zeros(1, 2048))
    with pytest.raises(TypeError):
        formula_graph('q', 'C2H6O', truth_smiles='CCO')


def test_spectral_conditions_require_the_declared_bridge():
    graph = formula_graph('q', 'CH4')
    with pytest.raises(ValueError, match='projected'):
        pyg_batch([graph], torch.zeros(1, 4096))
    with pytest.raises(ValueError, match='finite'):
        pyg_batch([graph], torch.full((1, 2048), float('nan')))
    with pytest.raises(ValueError, match='unique'):
        pyg_batch([graph, graph], torch.zeros(2, 2048))
