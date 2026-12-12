import numpy as np

from scripts.discovery import inverse_edit_isomers as study


def test_equal_shift_credit_and_additive_set_nll():
    # First owner has 2 positive shifts (1/2, 1/3) and one irrelevant isomeric group.
    owner = np.array([0] * 7 + [1])
    target = np.array([0, 0, 0, 0, 0, 0, 1, 2])
    shift = np.array([2, 0, 0, 1, 0, 2, 2, 2])
    positive = np.array([0, 0, 0, 0, 1, 1, 0, 1], bool)
    layout = study.groups(owner, target, shift, positive)
    np.testing.assert_array_equal(layout[4], [3, 2, 1])
    np.testing.assert_array_equal(layout[5], [True, True, False])
    full = np.zeros((2, 6))
    full[0, 3:] = np.log([7 / 2, 7 / 6, 6 / 2])
    out = study.metrics(np.zeros(8), owner, positive, layout, full)
    np.testing.assert_allclose(out[0], [np.log(7 / 6), np.log(6 / 5), np.log(5 / 2), np.log(6) / 2, 5 / 12])
    np.testing.assert_allclose(out[1], [0, 0, 0, 0, 1])
