"""Validate decomposed raw diagnostics on a measured position-axis fixture."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_repeat_grade as grade


def example():
    groups = np.array([[5, 8, 5, -1], [9, 3, 7, 3], [1, -1, -1, -1], [-1] * 4], dtype=np.int32)
    target = np.array([2, 1, 0, 4])
    rng = np.random.default_rng(15)
    scores = rng.normal(size=groups.shape)
    scores[groups < 0] = 0
    menu = SimpleNamespace(sid=groups.copy(), groups=groups, scores=scores, valid=groups >= 0)
    return menu, target


def test_exact_loss_and_likelihood_weight_gradient():
    m, target = example()
    anchor = np.sin(m.scores)
    delta = m.scores - anchor
    g = grade.pg.geometry(m.groups)
    t = grade.pg.answers(g, target)
    loss, derivative = grade.movement(g, t, m.scores, anchor)

    def compute(beta):
        return grade.pg.loss(grade.pg.probabilities(g, anchor + beta * delta), t)

    np.testing.assert_allclose(loss, compute(1.0), atol=1e-12)
    numerical = (compute(1.00001) - compute(0.99999)) / 2e-5
    np.testing.assert_allclose(derivative, numerical, atol=1e-9)
    np.testing.assert_allclose(loss[:, 2], loss[:, :2].sum(1))
    np.testing.assert_allclose(derivative[-1], np.zeros(3))


def test_full_family_has_unique_signed_comparisons():
    m, _ = example()
    base = dict(joint=m.scores, transfer=m.scores * 0.7, chemical=m.scores * 0.2, physical=m.scores * 0)
    responses = np.zeros((len(grade.issue.READERS), 2, *m.sid.shape), np.float32)
    keys = dict(grade.issue.prices(m, base, responses))
    signed = {p + "." + k for p in grade.issue.inputs.POLICIES for k in keys}
    pairs = grade.contrasts()
    assert len(pairs) == len(set(pairs)) and all(a != b and a in signed and b in signed for a, b in pairs)
    assert tuple(grade.PRIMARY.split(" - ")) in pairs


def test_unassigned_composition_is_not_nitrogen_free():
    f = np.array([[3, 0, 0, 5], [4, 0, 1, 0], [7, 2, 0, 0]])
    cells = grade.chemistry(np.array([0, -1, 1, 2]), f)
    np.testing.assert_array_equal(cells["nitrogen_free"], [True, False, False, True])
    np.testing.assert_array_equal(cells["oxygen_rich"], [True, False, False, False])
    np.testing.assert_array_equal(cells["complement"], [False, False, True, True])
    with pytest.raises(ValueError, match="index"):
        grade.chemistry(np.array([0, -2]), f)


def test_grader_refuses_every_other_role():
    with pytest.raises(ValueError, match="exposed"):
        grade.attach("receiver")
