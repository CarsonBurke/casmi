import numpy as np
import pytest

from scripts.discovery import unified_parity as parity


def test_unambiguous_duplicate_addresses_are_physical():
    ids = np.array([5, 9, 1])
    mask, local = parity.contacts(np.array([2, 1, 5]), ids, 2)
    np.testing.assert_array_equal(mask, [False, True, True])
    np.testing.assert_array_equal(local, [2, 0])
    with pytest.raises(ValueError, match="unverified"):
        parity.contacts(np.array([5]), np.r_[ids, 5], 1)
    with pytest.raises(ValueError, match="unverified"):
        parity.contacts(np.array([5]), ids, 0)


def test_fixed_score_uses_big_endian_bits_and_global_norm():
    bits = np.zeros(1152, np.uint8)
    bits[[0, 256, 768, 1024]] = 128
    query = np.zeros(9472, np.float32)
    query[[0, 2048, 6144, 8192]] = [1, 2, 3, 4]
    np.testing.assert_array_equal(parity.split(bits, query, 8), [8, 5, 3, 0.5, 1, 1.5, 2, 4])
