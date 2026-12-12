"""Ordering and spacing changes at fixed physical score support."""

import numpy as np
import pytest

from scripts.discovery import physical_centers_grade as audit


def split(x, y):
    # First slot is truth throughout these examples.
    target = np.zeros(len(x), int)

    def loss(z):
        return np.logaddexp.reduce(z, axis=1) - z[:, 0]

    return audit.decompose(audit.curve(x, target), audit.curve(y, target), loss(x) - loss(y))


def test_permutation_spacing_and_shift():
    x = np.array([[2, 1, -np.inf], [6, 3, 0], [4, 3, 1]])
    y = np.array([[1, 2, -np.inf], [2, 1, 0], [5, 4, 2]])
    terms = split(x, y)
    np.testing.assert_allclose(terms[0], [-1, -1, 0], atol=1e-14)
    assert terms[1, 1] == 0 and terms[1, 2] < 0
    np.testing.assert_allclose(terms[2], 0, atol=1e-14)
    np.testing.assert_allclose(split(y, x), -terms, atol=1e-14)


def test_tie_spans_retain_equal_credit_at_both_orders():
    a = np.array([[3, 3, 0], [1, 1, 1], [0, 2, 0]])
    b = np.array([[1, 2, 5], [2, 7, 1], [5, 2, 1]])
    i = np.zeros(3, int)
    cross = audit.at(audit.curve(b, i), audit.curve(a, i))
    np.testing.assert_allclose(cross, [3.5, 10 / 3, 1.5])
    # On a's curve the answer moves from 0 to 3. On b's, from 1 to
    # an average of 3.5. The order component is the mean loss change.
    assert split(a, b)[0, 1] == -2.75


def test_missing_answers_have_no_conditional_rank():
    with pytest.raises(ValueError, match="retained"):
        audit.curve(np.zeros((1, 3)), np.array([3]))
    with pytest.raises(ValueError, match="padding"):
        audit.curve(np.array([[1, -np.inf]]), np.array([1]))
