import numpy as np

from scripts.discovery import rel_completion_placement_grade as grade


def test_exact_tie_crossing_reciprocal_cutoff():
    rr, hits = grade.ranks(np.array([24, 25, 0]), np.array([2, 2, 3]))
    np.testing.assert_allclose(rr, [0.02, 0, (1 + 0.5 + 1 / 3) / 3])
    np.testing.assert_allclose(hits[0], [0, 0, 1 / 3])


def test_prefix_ties_and_conditional_probabilities():
    d = dict(counts=np.array([2, 3, 1]), target=np.array([0, 2, 0]), single=np.array([1, 1, 2, 1, 1, 0]))
    z = np.log(np.array([0.93, 0.07, 0.85, 0.075, 0.075, 1]))
    r = grade.measure(d, np.repeat(z[:, None], len(grade.ARMS), axis=1))
    np.testing.assert_allclose(r["p90"], [[1, 0.93, 1], [3, 1, 1], [1, 1, 1]])
    np.testing.assert_allclose(r["measurements"][:, 0, 3], [0.93, 0.075, 1])
    np.testing.assert_allclose(r["equal"][:, 0, 1], [1, 0.75, 1])


def test_uniform_context_with_strongly_unequal_multiplicity():
    rr = np.repeat([1, 0.5, 0.25, 0.25], 9).reshape(4, 9)
    d = dict(
        owner=np.array([1, 2, 1, 1]),
        family=np.array([3, 4, 3, 3]),
        n_equal=np.ones(4),
        equal=np.stack([rr, rr], 2),
    )
    out = grade.summary(d, np.ones(4, bool), equal=True)
    assert out["means"]["native"]["rr"] == 0.5
    assert out["oracle_rr"]["paired"] == 0.75
