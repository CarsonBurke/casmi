import numpy as np

from scripts.discovery import cleavage_opportunity as o


def fixture():
    idx = np.array([[1, 2, 3, 0]], np.int32)
    atoms = np.array([0, 9, 9, 11], np.int32)
    cuts = np.array([0, 1, 4, 3], np.int32)
    x = np.zeros((1, 96, 16), np.float32)
    x[0, :4, 0] = [70.0, 80.0, 70.001, 100.0]
    x[0, :4, 2] = 150.0
    x[0, :4, 3] = [0.7, 0.3, 0.5, 0.5]
    x[0, :4, 5] = [0.0, 0.0, 1.0, 1.0]
    x[0, :4, 8] = [1.0, 1.0, 1.0, 1.0]
    x[0, :4, 10] = [20.0, 20.0, 45.0, 45.0]
    off = np.array([0, 2, 5, 7, 7], np.int32)
    hits = np.zeros((7, 8), np.uint8)
    hits[:, 0] = [0, 0, 0, 1, 2, 1, 3]
    hits[3, 4:] = 255
    formula = np.array([[1, 1, 2, 0]], np.int32)
    z = np.array(
        [
            [
                [1.0, -0.5, 1.5, 1.0, 0.8],
                [3.0, -1.0, 4.0, 2.0, 2.8],
                [1.0, -1.0, 2.0, 0.9, 0.9],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ],
        np.float32,
    )
    return idx, atoms, cuts, x, off, hits, formula, z


def test_correct_opportunities_and_candidate_removal():
    args = fixture()
    values, counts = o.compute(*args)
    assert np.isfinite(values).all()
    assert counts[0, :, 3].tolist() == [1, 3, 2, 0]
    assert counts[0, :, 12].tolist() == [1, 2, 0, 0]
    assert not values[0, 3].any() and not counts[0, 3].any()
    assert np.isclose(values[0, 1, 0], -1.0)
    assert np.isclose(values[0, 1, 4], -3.0)
    assert values[0, 2, 4] == 0
    # Changing own assignments, marks and evidence leaves the estimates
    # dependent only on candidate's own opportunity count and held rate.
    args[5][2:5, 0] = 3
    args[-1][0, 1, [0, 2, 3]] += 20
    varied, _ = o.compute(*args)
    np.testing.assert_allclose(values[0, 1, :10], varied[0, 1, :10], atol=1e-6)


def test_permutation_equivariance():
    idx, atoms, cuts, x, off, hits, formula, z = fixture()
    v, c = o.compute(idx, atoms, cuts, x, off, hits, formula, z)
    order = np.array([2, 0, 3, 1])
    offsets = np.r_[np.int32(0), np.diff(off)[order].cumsum(dtype=np.int32)]
    shuffled = np.concatenate([hits[off[i] : off[i + 1]] for i in order])
    v2, c2 = o.compute(
        idx[:, order].copy(), atoms, cuts, x, offsets, shuffled, formula[:, order].copy(), z[:, order].copy()
    )
    np.testing.assert_allclose(v[:, order], v2, atol=1e-6)
    np.testing.assert_equal(c[:, order], c2)


def test_no_self_reference_for_singleton():
    idx, atoms, cuts, x, off, hits, formula, z = fixture()
    idx[:, 1:] = 0
    off[2:] = off[1]
    delta, _ = o.compute(idx, atoms, cuts, x, off, hits, formula, z)
    assert not delta[:, :, :10].any()


def test_negative_and_positive_mass_error_have_same_reliability():
    a = np.zeros(8, np.uint8)
    a[4:] = np.array([-100, 100], dtype="<i2").view(np.uint8)
    b = np.zeros_like(a)
    b[4:] = np.array([100, -100], dtype="<i2").view(np.uint8)
    assert o.reliability(a, 70.0, 150.0) == o.reliability(b, 70.0, 150.0)
