import numpy as np
import pytest

from scripts.discovery import neighbor_adaptation_issue as model


@pytest.mark.slow(reason="Compile rooted set projection and sparse posting intersections")
def test_projection_permutation_and_tanimoto():
    atom = np.array([1, 3, 7], np.int32)
    bonds = np.array([(1 << 16) + (1 << 8), (1 << 16) + (2 << 8) + 1], np.int32)
    back = np.array([(1 << 16) + (1 << 8) + 2, (1 << 16) + 1], np.int32)

    def project(atom, bonds):
        row = np.empty(4 * len(atom), np.uint64)
        size = model.collect(atom, bonds, row)
        return row[:size]

    a, b = project(atom, bonds), project(atom[::-1].copy(), back)
    np.testing.assert_array_equal(a, b)
    c = project(atom + np.array([0, 1, 0], np.int32), bonds)
    data = (np.array([0, len(a)]), np.r_[a, c], np.array([len(a), len(c)]))
    query = (np.array([[0, 1]]), *data)
    output = np.zeros((1, 1, 2, 2))
    model.intersection(query, query, np.array([[0]]), 0, 1, output)
    ratio = len(set(a) & set(c)) / len(set(a) | set(c))
    np.testing.assert_allclose(output[0, 0], [[1, ratio], [ratio, 1]])


def test_exact_gradient_cancels_shared_candidate_support():
    p = np.array([[[0.4, 0.4, 0.2]]])
    scores = np.array([[[[0.8, 0.3], [0.2, 0.3], [0.4, 0.3]]]])
    g, m = model.mistake(p, scores)
    np.testing.assert_allclose(m, [[0.6]])
    np.testing.assert_allclose(g, [[[0.32, 0.0]]])


@pytest.mark.slow(reason="Compile the reciprocal matching kernel")
def test_common_edit_reversal_and_unrelated_molecules():
    from scripts.discovery import neighbor_adaptation_edits as edits

    refs = np.array([[0]])
    idx = np.array([[0, 1]])
    tokens = np.array([1, 3, 5, 2, 3, 5], np.uint64)
    table = (idx, np.array([0, 3, 6]), tokens, np.array([3, 3], np.int32))
    out = np.zeros((1, 1, 3, 2))
    maximum = np.zeros((1, 1))
    p = np.array([[0.7, 0.3]])
    q = np.array([[0.5, 0.5]])
    edits.align(table, table, refs, p, q, 0, 1, out, maximum)
    np.testing.assert_allclose(out[0, 0], [[0.3, -0.7], [0.5, -0.5], [0.3, -0.7]])
    np.testing.assert_allclose(maximum, 1)
    out.fill(0)
    edits.align(table, (idx[:, ::-1].copy(), *table[1:]), refs, p, q, 0, 1, out, maximum)
    np.testing.assert_allclose(out[0, 0, 0], [-0.3, 0.7])
    out.fill(0)
    edits.align(table, (idx, table[1], tokens + 10, table[3]), refs, p, q, 0, 1, out, maximum)
    np.testing.assert_allclose(out, 0)


def test_conditional_odds_and_reverse_assignment():
    from scripts.discovery import neighbor_adaptation_calibration as calibration

    affinity = np.zeros((1, 4, 5))
    affinity[0, :, 0] = [0.8, 0.6, 0.4, 0.2]
    affinity[0, :, 3] = 10
    similarity = np.array([[[0.3, 0.2, 0], [1.0, 0.1, 0], [0.1, 0.2, 0], [0.2, 0.5, 0]]])
    valid = np.array([[True, True, False]])
    x, _, reach = calibration.design(affinity, similarity, valid)
    y, _, _ = calibration.design(affinity, similarity, valid, reverse=True)
    np.testing.assert_allclose(reach, [0.5])
    np.testing.assert_allclose(x[:, :, : calibration.SYMMETRIC], y[:, :, : calibration.SYMMETRIC])
    np.testing.assert_allclose(x.sum(1), 0, atol=1.0e-14)
    np.testing.assert_allclose(y[:, 2, :], 0)
    assert x[0, 0, -1] > y[0, 0, -1]
    beta, stats = calibration.fit(np.array([[[1.0], [-1.0]]]), np.zeros((1, 2)), np.array([0]))
    assert beta[0] > 0 and stats["end"] < stats["start"]
