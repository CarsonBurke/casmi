import numpy as np

from scripts.v34.mass_read import alternatives, odds


def test_multiplicity_and_concentration_separate():
    owner = np.repeat([0, 1], 3)
    gen = np.tile([False, True, True], 2)
    d = np.array([1.0, 2.0, 2.0, 1.0, 2.0, -998.0])
    count, peak = alternatives(np.array([0, 3]), owner, gen, d, 2)
    np.testing.assert_allclose(odds(owner, gen, peak), [1, 1])
    np.testing.assert_allclose(odds(owner, gen, count), [1, 1 - np.log(2)])
    np.testing.assert_allclose(odds(owner, gen, d), [1 + np.log(2), 1])


def test_proposer_groups_with_missing_sources():
    owner = np.array([0, 0, 0, 0, 1])
    channel = np.array([0, 1, 2, 1, 1], dtype=np.uint8)
    d = np.array([0.0, 0.0, 0.0, 1.0, 7.0])
    count, peak = alternatives(np.array([0, 4]), owner, channel, d, 3)
    np.testing.assert_allclose(count, d - np.log([1, 2, 1, 2, 1]))
    np.testing.assert_allclose(peak[[0, 2, 4]], [0, 0, 7])
    np.testing.assert_allclose(np.logaddexp(peak[1], peak[3]), 1)
