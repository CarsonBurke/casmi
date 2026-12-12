import numpy as np
import pytest

from casmi.models.inverse import analog_memory_support as support


def test_every_group_and_control_on_known_drawing():
    g = np.random.default_rng(14)
    words = g.integers(256, size=(4, 1152), dtype=np.uint8)
    rows = np.array([[0, 1], [1, -1]], np.int32)
    features = np.array(
        [[[0.2, 0.8, 0.9, 7, 1.0], [0.5, 0.5, 0, 4, 0.5]], [[0.4, 0, 0, 3, 0.5], [0] * 5]], np.float32
    )
    values = np.zeros((2, 3, 13), np.float32)
    positions = np.array([[1, -1, 2], [0, 3, -1]], np.int32)
    demote = np.array([2, 3, 0, 1], np.int32)
    sizes = support.populations(words)
    assert np.array_equal(sizes.sum(1), np.unpackbits(words, axis=1).sum(1))
    support.score_block(np.array([1, 0]), positions, words, words, sizes, rows, features, values, demote)

    def sim(a, b, low=0, high=1152):
        x, y = words[a, low:high], words[b, low:high]
        return np.unpackbits(x & y).sum() / np.unpackbits(x | y).sum()

    assert values[1, 0, 0] == 1.0
    assert np.isclose(values[0, 0, 0], (2 * sim(0, 0) + sim(0, 1)) / 3)
    assert np.isclose(values[0, 0, 12], (2 * sim(0, 2) + sim(0, 3)) / 3)
    assert np.allclose(values[0, 0, 1:7], [1, np.sqrt(0.5), 0.2, 0.8, 0.8, 0.9])
    assert np.allclose(
        values[0, 1, 7:11],
        [
            (2 * sim(3, 0, a, b) + sim(3, 1, a, b)) / 3
            for a, b in [(0, 256), (256, 768), (768, 1024), (1024, 1152)]
        ],
    )
    assert not values[1, 1].any() and not values[0, 2].any()


def test_does_not_read_an_unexposed_owner():
    bits = np.zeros((2, 1152), np.uint8)
    rows = np.array([[-1]], np.int32)
    evidence = np.zeros((1, 1, 5), np.float32)
    values = np.zeros((1, 1, len(support.NAMES)), np.float32)
    counts = support.populations(bits)
    args = (np.arange(1), np.array([[1]], np.int32), bits, bits, counts, rows, evidence, values)
    support.score_block(*args)
    assert not values.any()
    rows[0, 0] = 2
    with pytest.raises(ValueError, match="addresses"):
        support.score_block(*args)
