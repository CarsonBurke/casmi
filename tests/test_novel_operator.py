import numpy as np

from casmi.inverse import novel_operator as law


def test_owner_local_support_and_parent_votes():
    ptr = np.array([0, 3, 3, 4])
    origin = np.array([0, 2, 3, 0])
    size = np.array([2, 1, 2, 2])
    parents = np.array([5, 5, 7, 5])
    order = np.array([2, 1, 1, 1, 0])
    off, code, bounds, physical, degree, stats = law.project(ptr, origin, size, parents, order, 3)
    np.testing.assert_array_equal(code, [0, 1, 1, 1, 2, 3, 4])
    np.testing.assert_array_equal(bounds, [0, 3, 3, 5])
    np.testing.assert_array_equal(physical, [2, 1, 0, 2, 1])
    np.testing.assert_array_equal(degree, [1, 2, 1, 1, 1])
    np.testing.assert_array_equal(stats[:, 0], [1, 1, 1, 0])
    digest = np.array([10, 20, 30])
    hit, assigned = law.resolve(ptr, off, code, physical, digest, np.array([20, 10, 30]))
    np.testing.assert_array_equal(hit, [1, 0, 0, 0])
    np.testing.assert_array_equal(assigned, [1, -1, 3])
    p = law.uniform(ptr, off, code, bounds, np.log(np.array([2.0, 1.0, 1.0, 2.0])))
    np.testing.assert_allclose(p, [0.25, 0.625, 0.125, 0.5, 0.5])
