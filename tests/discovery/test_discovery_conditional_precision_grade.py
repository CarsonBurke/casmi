"""Precision identification and proper-score diagnostics on tiny menus."""

import numpy as np
import pytest

from scripts.discovery import conditional_precision_grade as audit


def test_positive_scales_recovered_through_fp32_offsets_and_padding():
    rng = np.random.default_rng(93)
    base = rng.normal(0, 8, (90, 11)).astype(np.float32)
    base[::3, -2:] = -np.inf
    base[0, 1:] = -np.inf
    chemistry = rng.normal(0, 3, (90, 11)).astype(np.float32)
    beta = np.linspace(0.1, 2.3, 90, dtype=np.float32)
    measured = audit.powers(base, base + chemistry, base + chemistry * beta[:, None])
    assert measured.resolved[1:].all() and not measured.resolved[0]
    assert (measured.lower <= beta).all() and (measured.upper >= beta).all()
    np.testing.assert_allclose(measured.value[1:], beta[1:], rtol=2e-6)


def test_direction_change_is_not_a_power():
    base = np.zeros((1, 3), np.float32)
    erased = np.array([[0, 1, -1]], np.float32)
    for proposed in (-erased, np.array([[0, 2, -1]], np.float32)):
        with pytest.raises(ValueError, match="positive power"):
            audit.powers(base, erased, proposed)


def test_endpoint_derivatives_bracket_actual_change_and_ignore_outside():
    old = np.array([[0, 0, -np.inf], [1, 0, 0], [-1, 1, 0]], np.float32)
    new = np.array([[np.log(3), 0, -np.inf], [9, -2, 0], [1, -1, 0]], np.float32)
    target = np.array([0, 3, 2])
    scores = audit.derivatives(old, new, target)
    np.testing.assert_allclose(scores[0], [-np.log(3) / 2, np.log(2 / 3), -np.log(3) / 4], atol=2e-8)
    np.testing.assert_array_equal(scores[1], 0)
    assert scores[2, 0] < 0 and scores[2, 2] > 0 and scores[2, 1] == pytest.approx(0)
    with pytest.raises(ValueError, match="retained"):
        audit.derivatives(old, new, np.array([2, 3, 2]))
