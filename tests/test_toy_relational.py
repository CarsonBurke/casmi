import numpy as np

from scripts.toys.relational import align, endpoints, fit, metric, tanimoto


def test_alignment_marks_unchanged_and_shifted_peaks_once():
    a, b = (
        (np.array([30.0, 60.0, 90.0]), np.array([0.4, 0.5, 0.6])),
        (np.array([30.0, 50.0]), np.array([0.8, 0.6])),
    )
    w, i, j, shifted = align(a, b, 10.0)
    assert set(zip(i, j, shifted, strict=True)) == {(0, 0, False), (1, 1, True)}
    assert np.isclose(w.sum(), 0.62)


def test_relation_can_identify_neither_endpoint_when_both_pairings_fit():
    z = np.array([[0.0, -np.inf], [-np.inf, 0.0]])
    assert endpoints(z) == [(0.75, 0.5), (0.75, 0.5)]
    assert metric(np.array([0.0, 1.0, 0.0])) == (np.mean([0.5, 1 / 3]), 0.0)
    assert tanimoto(np.array([[3]], np.uint64), np.array([[1]], np.uint64)).item() == 0.5


def test_conditional_fit_handles_rectangular_panels():
    edges = [{"x": np.array([[[2.0], [0.0]], [[1.0], [0.0]]])}, {"x": np.array([[[2.0]], [[0.0]]])}]
    beta, info = fit(edges, 2, [0])
    assert beta[0] > 0
    assert info["gradient"] < 2.0e-6
