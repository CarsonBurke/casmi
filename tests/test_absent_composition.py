from types import SimpleNamespace

import numpy as np
import pytest

from casmi.e2s import isomers
from casmi.inverse import absent_composition as model


@pytest.mark.slow(reason="Compile exact displacement membership")
def test_omitted_equations_match_explicit_parent_buckets():
    x = np.array([[22, 31, 2, 2] + [7] * 12, [18, 24, 3, 4] + [7] * 12], np.int32)
    masks = np.array([[2**64 - 1, 2 ** (model.N_SHIFT - 64) - 1], [2**30 + 1, 2**11]], np.uint64)
    keys, count = model.support(x, masks)
    np.testing.assert_array_equal(keys, isomers.formula_keys(x))
    for i, values in enumerate(x):
        admitted = [k for k in range(model.N_SHIFT) if int(masks[i, k // 64]) >> (k % 64) & 1]
        source = model.buckets(values - model.law.DELTA[admitted])
        assert count[i, 0] == len(admitted)
        assert all(count[i, 1 + b] == int((source != b).sum()) for b in range(model.PARTITIONS))
    masks[0, 1] |= np.uint64(1 << 63)
    with pytest.raises(ValueError, match="unknown"):
        model.support(x, masks)


def test_rank_removes_hidden_sources_and_uses_only_target_keys_for_ties():
    key = np.array([9, 7, 8], np.uint64)
    z = np.array([0.0, 0.0, -2.0])
    gain = np.array([0.0, 0.0, 4.0])
    counts = np.array([[2, 0, 2, 2, 2], [1, 1, 0, 1, 1], [4, 4, 2, 2, 4]])
    width, ix, norm, p = model.rank(key, z, gain, counts, depth=2)
    assert width.tolist() == [3, 2, 2, 3, 3]
    assert ix[0, 0].tolist() == [1, 0] and not (ix[1] == 0).any() and not (ix[2] == 1).any()
    assert ix[0, 1, 0] == 2 and ix[0, 2, 0] == 0 and ix[0, 3, 0] == 2
    np.testing.assert_allclose(np.exp(norm[1, 2]), 1 + 4 * np.exp(-2))
    np.testing.assert_allclose(p[1, 2], 1 / (1 + 4 * np.exp(-2)))
    with pytest.raises(ValueError, match="ambiguous"):
        model.rank(np.array([8, 8, 9], np.uint64), z, gain, counts)


def test_repeat_context_skips_empty_owners_and_preserves_declared_folds():
    m = np.arange(4)
    x = SimpleNamespace(counts=np.array([1, 0, 1, 2]), adduct=m, mz=m, values=m[:, None])
    assert model.select(x, np.array([3, 1, 0])).mz.tolist() == [2, 3, 0]
    z = np.zeros((5, model.field.WIDTH))
    z[:, 0] = np.arange(5.0)
    w = {1: np.ones(model.field.WIDTH), 2: np.ones(model.field.WIDTH) * 2}
    y = model.measurement(z, np.array([2, 0, 2, 1]), np.array([2, 1, 1, 2]), w)
    assert y.tolist() == [0, 2, 2, 3, 8]


def test_empty_owner_is_never_silently_eligible():
    z = np.empty(0)
    n, ix, normal, p = model.rank(z, z, z, np.empty((0, 5)))
    assert not n.any() and (ix == -1).all() and np.isneginf(normal).all() and not p.any()
