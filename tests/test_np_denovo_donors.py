import numpy as np
from rdkit import Chem

from casmi.structure.graph import _columns, drawn_graph
from scripts.specworld.np_denovo_donors import _certified_far, _project_signatures, classify_pairs, filter_ranked


def _graphs(smiles):
    records, counts = _columns([drawn_graph(Chem.MolFromSmiles(s)) for s in smiles])
    return records | {name: np.r_[0, values.cumsum()] for name, values in counts.items()}


def test_far_donors_share_native_rank_and_reject_missing_graphs():
    columns = _graphs(["CC", "CCC", "CCCCCC", "CCNCCCC", ""])
    offsets, states, by_mol = _project_signatures(np.arange(5), columns)
    neighbors = np.array([[4, 2, 1, 3], [2, 3, -1, -1]], np.int32)
    scores = np.arange(16, dtype=np.float32).reshape(2, 4, 2)
    donor, sim, counts = filter_ranked(np.array([0, 4]), np.array([0, 1]), neighbors, scores, by_mol,
                                       offsets, states, 3)
    np.testing.assert_array_equal(donor, [[2, 3, -1], [-1, -1, -1]])
    np.testing.assert_array_equal(sim[0, :2], scores[0, [1, 3]])
    np.testing.assert_array_equal(sim[0, 2], [0, 0])
    np.testing.assert_array_equal(counts, [[4, 2, 2], [2, 2, 0]])


def test_bound_is_conservative_at_six_and_exact_fallback_classifies_pairs():
    columns = _graphs(["CC", "CCC", "C.C.C.C", "O", "C.C.C.C.C.C.C", ""])
    rows = np.arange(6)
    offsets, states, inverse = _project_signatures(rows, columns)
    # Six changes: three inserted isolated C atoms with one H-count change each.
    assert not _certified_far(inverse[2], inverse[4], offsets, states)
    assert classify_pairs([0, 2, 3, 5], [1, 4, 4, 2], columns) == ["near", "near", "far", "unresolved"]
