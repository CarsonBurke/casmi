import numpy as np

from casmi.denovo.tokens import Vocab
from scripts.discovery.leader_channel_writer import population, read_sequences, spell


def test_normalized_predictive_law_with_and_without_spectral_neighbors():
    # At the first symbol only EOS or the two known atom tokens can occur.
    bank = np.array([1, 3, 2, 1, 4, 2], np.uint8)
    off = np.array([0, 3, 6], np.int64)
    prior = population.py_func(bank, off, 5)
    spellings = np.array([1, 2, 1, 3, 1, 4], np.uint8)
    bounds = np.array([0, 2, 4, 6], np.int64)
    scores = read_sequences.py_func(
        prior, bank, off, np.array([0, 3]), spellings, bounds, np.array([[0]]), np.ones((1, 1))
    )
    np.testing.assert_allclose(np.exp(scores).sum(axis=0), 1.0)
    assert scores[1, 1] > scores[2, 1]
    assert scores[1, 0] == scores[2, 0]


def test_sparse_rows_cannot_leak_the_previous_owner():
    bank = np.array([1, 3, 2, 1, 4, 2], np.uint8)
    off = np.array([0, 3, 6], np.int64)
    prior = population.py_func(bank, off, 5)
    scores = read_sequences.py_func(
        prior, bank, off, np.array([0, 1, 2]), bank, off, np.array([[0], [-1]]), np.ones((2, 1))
    )
    assert scores[0, 0] < scores[0, 1]
    assert scores[1, 0] == scores[1, 1]


def test_spelling_excludes_lexical_stereo_and_abstains_out_of_vocabulary():
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "O"))
    np.testing.assert_array_equal(spell("C[C@@H]O", vocab), spell("CCO", vocab))
    assert spell("CCBr", vocab) is None


def test_language_comparison_uses_ranked_keys_and_skips_absent_scores():
    from scripts.discovery.leader_channel_language import contrasts

    leaders = ((0, 1), (2, 3), (0, 3))
    h = np.array([False, True, False, True])
    x = np.array([3.0, 6.0, 4.0, 9.0])
    n = np.array([2, 2, 2, 0])
    scores = contrasts(leaders, h, x, n, 1.0).reshape(-1, 2)
    assert np.isclose(scores[0, 0], np.arcsinh(3.0))
    assert np.all(scores[1:4] == 0.0)
    assert np.isclose(scores[4, 0], np.arcsinh(2.0))
