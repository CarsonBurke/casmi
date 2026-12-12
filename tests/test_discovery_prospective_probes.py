import numpy as np

from scripts.discovery import prospective_probes as probes


def test_direction_is_odd_and_double_supported_has_zero_response():
    a = np.array([[0, 1, 2], [0, 2, 0], [3, 1, 0]], np.uint8)
    b = np.array([[2, 3, 0], [0, 0, 0], [0, 0, 0]], np.uint8)
    price = probes.price(a, b)
    assert np.array_equal(price, -probes.price(b, a))
    assert np.allclose(price / np.log(2), [0, 1, np.sqrt(2)])


def test_preserve_formula_offset_under_extreme_likelihoods():
    groups = np.array([2, 4, 2])
    prior = np.array([5001.0, -5000.0, 4999.0])
    delta = probes.within(groups, prior, np.array([0.5, -5.0, 2.0]))
    ix = groups == 2
    assert abs(delta[1]) < 1e-9
    assert abs(delta[2] - delta[0] - 1.5) < 1e-9
    assert abs(np.logaddexp.reduce(prior[ix]) - np.logaddexp.reduce(prior[ix] + delta[ix])) < 1e-9


def fixture(m):
    k = 7
    head = np.zeros((k, 96), np.uint8)
    fine = np.zeros((2, 3, k, m), np.uint8)
    fine[:, 0, 1, ::2] = 1
    fine[:, 1, 3, 1::3] = 3
    fine[:, 2, 5, ::5] = 2
    idx = np.arange(m)
    active = np.zeros((1 if m else 0, k), np.uint16)
    active[:, 1] = 4
    return (
        np.ones(k, int),
        np.arange(k),
        head,
        idx,
        fine,
        idx % 2 == 0,
        idx % 3 == 0,
        np.arange(len(active)),
        active,
        active,
    )


def test_frozen_contrasts_control_swap_and_no_eligible_measurements():
    x = fixture(25)
    sig, tie = probes.contrasts(*x)
    assert np.unique(tie).size == 1
    other = list(x)
    other[4] = x[4][:, [0, 2, 1]]
    reverse = probes.contrasts(*other)[0]
    reverse[probes.ARMS.index("null")] *= -1
    assert np.array_equal(sig, reverse)
    assert sig[probes.ARMS.index("component"), 1] > 0
    assert not sig[probes.ARMS.index("unanchored")].any()
    assert not probes.contrasts(*fixture(0))[0].any()
