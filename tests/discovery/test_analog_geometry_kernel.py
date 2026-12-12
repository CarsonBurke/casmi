import numpy as np

from scripts.discovery import analog_geometry_kernel as kernel


def test_similarity_and_padding():
    lib = np.zeros((3, 144), np.uint64)
    lib[0, 0] = 3
    lib[1, 0] = 1
    lib[1, 32] = 1
    lib[2, 128] = 1
    counts = np.column_stack(
        [np.bitwise_count(lib[:, i:j]).sum(1) for i, j in [(0, 32), (32, 96), (96, 128), (128, 144)]]
    ).astype(np.int32)
    rows = np.array([[0, 1, 2, -1]], np.int32)
    g = kernel.gram(rows, lib, counts)
    np.testing.assert_array_equal(g, g.swapaxes(1, 2))
    np.testing.assert_allclose(
        g[0, 0, 1].astype(float) / kernel.SCALE, [0.5, 0.0, 0.0, 0.0, 1 / 3], atol=1e-5
    )
    assert not g[0, 3].any()
    x = np.zeros((kernel.K, 4, 5), np.uint16)
    kernel.measure(np.array([3, 9]), np.array([1, 2]), lib, rows, lib, counts, x)
    np.testing.assert_array_equal(x[[3, 9]], g[0, 1:3])
