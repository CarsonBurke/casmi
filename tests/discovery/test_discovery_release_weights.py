from collections import Counter
from types import SimpleNamespace

import numpy as np

from scripts.discovery.release_weights import best_mix, conflict, gate_limits, gate_logit, geometry, q_weight


def test_gate_bounds_include_opposing_coefficients_and_off_center_optimum():
    def arm(a):
        return SimpleNamespace(gate_bias=a, gate_weights=[-a, a, 0, -a], w_c2_lo=1 - a, w_c2_hi=2 + 2 * a)

    old, new = arm(0.09), arm(0.11)
    limits = gate_limits(old, new)
    context = np.array([[-3, 3, 0, -4], [3, -2, 0, 2], [0, 0, 0, 0]])
    w = q_weight(new, gate_logit(new, context))
    v = q_weight(old, gate_logit(old, context))
    assert limits["lo"] == w.min() and limits["hi"] == w.max()
    assert np.max(abs(w - v)) <= limits["change_bound"]


def test_simplex_reach_can_require_combination_or_several_obstructing_rivals():
    # A single component beats both, or a single rival beats the entire simplex.
    assert best_mix(np.array([[2, -1], [1, -1]])) == "single"
    assert best_mix(np.array([[-2, -1], [1, -1]])) == "dominated"
    # Neither expert wins alone. The same-sign assertions hold with 3 components.
    assert best_mix(np.array([[2, -1, 0], [-1, 2, 0]])) == "mixture"
    assert best_mix(np.array([[1, -2, -1], [-2, 1, -1]])) == "blocked"
    assert best_mix(np.array([[-1, 1], [1, -1]])) == "boundary"


def test_same_formula_filter_and_ties():
    rows = np.array([1, 3, 2])
    truth = np.array([False, False, True, False])
    terms = np.array([[10, 0, 10, 10, 0], [0, 0, 3, 0, 0], [4, 0, 0, 0, 0], [0, 0, 0, 2, 0]])
    counts = Counter()
    conflict(counts, rows, terms, truth, np.zeros(4))
    assert counts["correct_neither_chose_third"] == counts["full_correct"] == counts["anchor_chosen"] == 1
    terms[2, 2] = 3
    conflict(counts, rows, terms, truth, np.zeros(4))
    assert counts["disagree"] == counts["ties"] == 1


def test_gate_can_fail_even_when_physics_alone_would_win():
    counts = Counter()
    # Truth at index 1 leads in physics. The S2 + q deficit is larger
    # than the physics gap for every allowed q multiplier.
    terms = np.array([[2, 1, 2, 0, 0], [0, 0, 0, 2, 0], [0, 0, 0, 0, 0]])
    gate = dict(lo=0.8, hi=2.3)
    geometry(counts, np.array([2, 1, 0]), 1, terms, np.full(3, 2.0), gate)
    assert counts == {"eligible": 1, "gate_dominated": 1, "any_single": 1}
    # If the rival instead has just a slightly stronger q term, the
    # current answer still loses but the low end of the gate rescues it.
    terms[0] = [0, 0, 3, 0, 0]
    geometry(counts, np.array([2, 1, 0]), 1, terms, np.full(3, 2.0), gate)
    assert counts["eligible"] == counts["any_single"] == 2
    assert counts["gate_single"] == 1
