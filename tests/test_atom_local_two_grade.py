"""Prefix interventions leave the unselected ranks and denominator unchanged."""

import numpy as np

from scripts.discovery import atom_local_two_grade as grade


def test_rerank_keeps_tail_absences_and_incumbent_ties():
    before = np.array([0, 1, 2, 3, 4, 25, 26, 530])
    # Move runner up to first, incumbent and third tied. Ties preserve incumbent order.
    scores = np.tile([1.0, 2.0, 1.0], (len(before), 1))
    np.testing.assert_array_equal(grade.rerank(before, scores), [0, 2, 1, 3, 4, 25, 26, 530])


def test_clairvoyant_extra_slot_count_omits_head():
    before = np.array([1, 2, 3, 4, 0])
    raw = np.array([[3, 1, 2], [3, 1, 2], [1, 2, 3], [1, 2, 3], [1, 2, 3]])
    out, delta = grade.ceiling(before, raw, 1)
    assert out["extra"] == 0.6
    assert out["hits"] == 1 and out["prefix_hits"] == 0
    np.testing.assert_allclose(delta, [0.0, 0.0, 2 / 3, 0.0, 0.0])
    out, delta = grade.ceiling(before, raw, 2)
    assert out["extra"] == 1.6
    assert out["hits"] == 1 and out["prefix_hits"] == 2
    np.testing.assert_allclose(delta, [0.0, -0.5, 0.0, 0.0, 0.0])
