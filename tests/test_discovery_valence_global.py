import numpy as np

from scripts.discovery import valence_global as law


def test_reranking_preserves_row_composition_and_source_even_with_missing_drawings():
    z = np.full((2, 384), -np.inf)
    loc = [0, 1, 2, 128, 129, 256]
    z[0, loc] = [8, 6, 7, 5, 4, 3]
    groups = np.full(z.shape, -1, np.int32)
    groups[0, loc] = [3, 3, 2, 3, 3, 3]
    effects = np.zeros((*z.shape, 2))
    effects[0, [1, 2, 129, 256], 0] = [10, 18, 5, 20]
    scores = law.transfer(z, groups, effects)
    assert scores[0, 0, loc].tolist() == [6, 8, 7, 4, 5, 3]
    assert np.array_equal(scores[3], z)
    assert np.array_equal(scores[4, :, 128:], z[:, 128:])
    assert np.array_equal(scores[6], z)
