import numpy as np

from scripts.specworld.diagnose_discrete_bridge import _masked_truth


def test_oracle_mask_is_symmetric_nested_and_does_not_mutate_truth():
    triangle = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=np.uint8)
    for count in range(5):
        masked, removed = _masked_truth(triangle, 892, count)
        assert removed == min(count, 3)
        assert (masked == masked.T).all()
        assert np.count_nonzero(triangle != masked) == 2 * removed
        if count:
            assert ((masked == 0) | (_masked_truth(triangle, 892, count - 1)[0] == masked)).all()
    np.testing.assert_array_equal(_masked_truth(triangle, 892, 0)[0], triangle)
