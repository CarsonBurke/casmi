import numpy as np
import pytest

from casmi.prior2.packed_store import PackedStore


def test_packed_projection_matches_mmap_across_extent_boundaries(tmp_path):
    path = tmp_path / "fp.npy"
    original = np.arange(34_000 * 32, dtype=np.uint64).reshape(-1, 32)
    np.save(path, original)
    rng = np.random.default_rng(0)
    requested = np.unique(np.r_[0, 511, 512, 32767, len(original) - 1,
                                rng.choice(len(original), 2000, replace=False)])
    store = PackedStore(path, workers=2)
    np.testing.assert_array_equal(store.take(requested), original[requested])
    np.testing.assert_array_equal(store.take([]), original[:0])
    with pytest.raises(ValueError):
        store.take([3, 2, 2])
