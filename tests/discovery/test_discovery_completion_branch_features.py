import numpy as np
import pytest

from casmi.inverse import completion_branch_features as fast
from scripts.discovery import inverse_writer_absent_bits as baseline


@pytest.mark.slow(reason="cold Morgan signature compilation")
def test_joint_descriptor_wire_and_dead_neighborhood_parity():
    counts, touched = np.zeros((2, fast.p.FP_DIM), np.int64)
    for n in (1, 2, 3, 6, 15, 63, 64, 65, 112):
        for ring in (True, False):
            if ring and n < 3:
                continue
            ends = np.array([(j, (j + 1) % n) for j in range(n - 1 + int(ring))], np.int64).reshape(-1, 2)
            z = np.full(n, 6 + (16 << 8) + (2 << 13) + (int(ring) << 18), np.int64)
            if n >= 5:
                z[3] = 7 + (15 << 8) + (int(ring) << 18)
            order = np.ones(len(ends), np.int64)
            expected, actual = np.zeros((2, 1152), np.uint8)
            baseline.projection(z, ends, order, expected, counts, touched)
            fast.encode(z, ends, order, actual, counts, touched)
            np.testing.assert_array_equal(expected, actual)
            assert not counts.any()
