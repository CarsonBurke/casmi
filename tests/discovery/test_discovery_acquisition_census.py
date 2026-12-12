import numpy as np

from scripts.discovery.acquisition_census import count


def test_distinguish_unique_repeated_drops_from_shared_and_singletons():
    def csr(rows):
        indices = np.array(sum(rows, []), np.int32)
        return np.r_[0, np.cumsum(list(map(len, rows)))], indices, np.ones(len(indices), np.float32)

    data = (
        csr([[2, 3], [0, 1], [1]]),
        csr([[0, 1, 2], [1], [0, 1, 2]]),
        csr([[0, 1], [1], [2]]),
    )
    # Owners zero and two share formula. One is alone.
    c, e = count(np.array([1, 0, 2]), np.array([0, 1, 3]), data, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(c[0, 0], [2, 2, 2, 2, 0, 0, 0])
    np.testing.assert_array_equal(c[0, 1], [1, 0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(c[1, 0], [1, 0, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(e[0, 0], [4, 4])
    np.testing.assert_array_equal(e[2, 0], [2, 1])
    # Now the other peer has neither of the missing first-channel tokens.
    adjusted = (
        csr([[2, 3], [0, 1], [2]]),
        csr([[0, 1, 2], [1], [2]]),
        csr([[0, 1], [1], [2]]),
    )
    c, _ = count(np.array([1, 0, 2]), np.array([0, 1, 3]), adjusted, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(c[0, 0], [2, 2, 2, 2, 2, 2, 0])
