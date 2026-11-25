import numpy as np
import torch

from casmi.analog_ctx.model import AnalogCtx, ContextBatch, GraphBatch, template_dropout
from casmi.analog_ctx.pack import pack_correspondence, pack_graphs
from casmi.chem import ELEMENTS


def test_packed_correspondence_excludes_ineligible_candidate_templates():
    atom = np.zeros((6, 9), np.int8)
    atom[:, 0] = [0, 1, 2, 0, 1, 2]
    bond = np.array([[0, 1], [1, 2], [0, 1], [1, 2]], np.uint8)
    feats = np.tile(np.array([[1, 0, 0]], np.int8), (4, 1))
    graph = pack_graphs(np.arange(2), atom, np.array([0, 3, 6]), bond, feats, np.array([0, 2, 4]), 4)
    mapped, changed = pack_correspondence(np.array([[0, 1]], np.int32), np.array([[1]], np.int32),
                                          np.array([[[True], [False]]]), *graph)
    assert mapped.tolist() == [[[[0, 1, 2, -1]], [[-1, -1, -1, -1]]]]
    assert not changed.any()


def test_withholding_is_common_to_candidates_and_handles_zero_templates():
    ranks = torch.tensor([[0, 1, 2, -1], [0, 1, 2, 3]])
    tanimoto = torch.tensor([[.8, .4, .5, .0], [.1, .2, .3, .4]])
    take = template_dropout(ranks, tanimoto, torch.tensor([1, 0]), torch.tensor([.7, .7]))
    assert take.tolist() == [[False, True, False, False], [False, False, False, False]]


def test_analog_reader_masks_self_and_empty_context_and_backpropagates():
    model = AnalogCtx(width=8, heads=2)
    graph = GraphBatch(torch.rand(3, 4, 9), torch.ones(3, 4, dtype=torch.bool), torch.full((3, 4, 2), -1),
                       torch.zeros(3, 4, 2, 3))
    peak = torch.rand(1, 1, 3, 11)
    batch = ContextBatch(peak, torch.ones(1, 1, 3, dtype=torch.bool), torch.zeros(1, 1, len(ELEMENTS)),
                         torch.tensor([[2]]), torch.tensor([[True]]), torch.tensor([0, 1]), torch.tensor([0, 0]),
                         torch.arange(4).expand(2, 1, 4), torch.zeros(2, 1, 4, dtype=torch.bool),
                         torch.tensor([[True], [False]]))
    scores, states = model(graph, batch)
    assert scores.shape == (2,)
    assert states.shape == (2, 8)
    assert torch.count_nonzero(states[1]) == 0
    assert torch.count_nonzero(states[0]) > 0
    atoms = model.graphs(graph)
    encoded_peaks = model.encode_peaks(batch.peaks, batch.delta_formula)
    cached_scores, cached_states = model.read(atoms, graph.valid, batch, peak_state=encoded_peaks)
    torch.testing.assert_close(cached_scores, scores)
    torch.testing.assert_close(cached_states, states)
    scores.sum().backward()
    assert model.queries.weight.grad is not None
    none, empty = model(graph, batch, torch.tensor([[False]]))
    assert torch.count_nonzero(none) == torch.count_nonzero(empty) == 0
