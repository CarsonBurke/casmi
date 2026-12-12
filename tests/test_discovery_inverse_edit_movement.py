import numpy as np

from scripts.discovery import inverse_edit_movement as m


def test_events():
    p = np.array([10.0, 20.0, 30.0, 40.0]), np.array([0.5, 0.5, 0.5, 0.5])
    c = np.array([10.0, 22.0, 30.0, 32.0, 41.0]), np.array([0.4, 0.3, 0.2, 0.1, 0.6])
    mass, y, w, similarity = m.events(c, p, 2.0)
    np.testing.assert_array_equal(mass, [10.0, 20.0])
    np.testing.assert_array_equal(y, [False, True])
    np.testing.assert_allclose(w, [0.2, 0.15])
    assert np.isclose(similarity, 0.45)


def test_placement():
    adduct = m.carrier("[M+H]+")
    mass = np.array([100.0, 120.0])
    inventory = mass, np.array([2, 0], np.uint64), np.array([0, 1], np.uint64), np.array([1, 2])
    moves = np.array([[0, 1, -1, -1], [0, 64, -1, -1], [4, 1, 64, 2]])
    x = m.site_features(mass + adduct.ion_mz(0), inventory, adduct, moves)
    np.testing.assert_allclose(x, [[[0.5, 0], [0, -0.5]], [[-0.5, 0], [0, 0.5]], [[0, 0], [0, 0]]])


def test_equivalent_moves():
    sites = np.array([[[0.5, 0]], [[0.5, 0]], [[-0.5, 0]]])
    row = (0, np.array([0, 0, 1]), np.zeros((1, 1)), sites, np.ones(1), np.ones(1), 0.8)
    strength, site, compare = m.intervention([row], 3, np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(strength, [0.8, 0.8, 0])
    np.testing.assert_allclose(site, [0.25, -0.25, 0])
    np.testing.assert_array_equal(compare, [True, True, False])


def test_local_order_does_not_cross_unrelated():
    from scripts.discovery.inverse_edit_adjacent import adjacent

    prices = np.array([3.0, 2.0, 1.0])
    # Last candidate would clear first, but cannot cross the middle with no witness.
    score = {(0, 2): -1.0}
    order, swaps = adjacent(np.arange(3), prices, score, 1)
    np.testing.assert_array_equal(order, [0, 1, 2])
    assert swaps == 0
    score[1, 2] = -0.5
    order, swaps = adjacent(np.arange(3), prices, score, 1)
    np.testing.assert_array_equal(order, [2, 0, 1])
    assert swaps == 2
