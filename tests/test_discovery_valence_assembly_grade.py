import numpy as np
import pytest

from scripts.discovery import valence_assembly_grade as judge


def test_catalogue_priority_and_omission():
    # First query has an indexed truth rescored high by both proposals,
    # and a catalogue rival which generated scores would promote.
    ids = np.array([[1, 1, 2, 1, 2, 1, 6], [7, 8, 9, 7, 11, 11, 13]])
    prices = np.array([[-np.inf, 1, 2, 5, 6, 4, 3], [-np.inf, 5, 6, 3, 4, 7, 1]])
    base, arms = judge.grade(ids, prices, 3)
    assert base[:, 3].tolist() == [0.5, 0]
    np.testing.assert_allclose(arms[0, 2, :, 3], [0.5, 1 / 3, 1])
    np.testing.assert_allclose(arms[1, 2, :, 3], [0.5, 0.25, 0.25])
    assert not arms[1, 1].any()
    ids[0, 3] = 7
    with pytest.raises(ValueError):
        judge.grade(ids, prices, 3)


def test_rank_boundary():
    scores = np.full((3, 26), -np.inf)
    scores[0, :24] = 2
    scores[0, 24:] = 1
    scores[1] = 1
    result = judge.credit(scores, np.array([25, 0, 0]))
    np.testing.assert_allclose(result[0], [1, 0, 0.5, 0.02])
    np.testing.assert_allclose(result[1], [1, 1 / 26, 25 / 26, np.sum(1 / np.arange(1, 26)) / 26])
    assert not result[2].any()


def test_resampling_whole_clusters():
    x = np.array([1, -1, 2, -2])
    result = judge.bands(np.array([0, 0, 1, 1]), x[:, None], 129)
    assert result["clusters"] == 2
    assert result["simultaneous95"] == [[0, 0]]
