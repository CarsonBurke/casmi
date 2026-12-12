"""Conditional grading distinguishes a lost edit from a different parent or composition."""

import numpy as np

from scripts.discovery import rel_completion_branch_grade as g


def test_conditional_rank_integrates_ties_and_charges_every_operator_to_its_owner():
    lp = np.tile(np.log([1, 0.5, 0.5, 0.2, 0.8])[:, None], (1, len(g.ARMS)))
    values, rank, cutoff = g.conditional(lp, np.array([1, 2, 2]), np.array([0, 1, 0]))
    np.testing.assert_allclose(values[:, 0, 1], [1, 0.75, 0.5])
    owner = np.array([0, 0, 2])
    retained = g.proposals(owner, rank, np.ones(4, bool), cutoff)
    assert retained["native"][:2] == [1, 2]
    summary = g.summarize(values, np.array([1, 2, 2]), owner, np.arange(4), np.ones(3, bool), cutoff)
    assert summary["means"]["native"]["rr"] == (0.875 + 0.5) / 2


def test_perfect_edit_removes_only_mass_of_right_parent_question():
    # A false alternative gets .20 from the right operator and .15 from another.
    result = g.compete(
        np.log([0.25, 0.35, 0.4]),
        np.array([0, 1, 1, 2]),
        np.array([0, 0, 1, 2]),
        np.array([True, False, False]),
        np.array([True, True, False]),
        np.array([0, -1, -1]),
        0,
        np.log([0.45, 0.15, 0.4]),
        np.log([0.25 / 0.45, 0.20 / 0.45]),
    )
    assert result["route"] == g.ROUTES.index("cross formula")
    np.testing.assert_allclose(result["credit"][:, 0], [1 / 3, 1 / 2, 1])
    np.testing.assert_allclose(result["retention"], 0.25 / 0.45)


def test_nearest_witness_only_decides_category():
    assert g.route(np.array([0, 1]), np.array([True, False]), np.ones(2, bool), np.ones(2, bool)) == 1
