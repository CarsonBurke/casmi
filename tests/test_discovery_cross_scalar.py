from types import SimpleNamespace

import numpy as np

from scripts.discovery import cross_scalar as prior
from scripts.discovery import cross_scalar_physical as replay


def test_addresses_keep_offers_across_tiles_and_exactly_one_shared():
    eligible = np.ones((4, 413), dtype=bool)
    eligible[0, :] = False
    eligible[2, 14:] = False
    eligible[3, 200:] = False
    shared = np.zeros_like(eligible)
    shared[1, 1:15] = True
    shared[2, :14] = True
    x = SimpleNamespace(eligible=eligible, shared=shared)
    seen = np.zeros_like(eligible, dtype=np.int32)
    for _, owner, slot in replay.addresses(x):
        assert slot.shape == (len(owner), 128)
        i, j = np.nonzero(slot >= 0)
        np.add.at(seen, (owner[i], slot[i, j]), 1)
    assert np.array_equal(seen[~shared], eligible[~shared])
    assert np.array_equal((seen * shared).sum(1), [0, 1, 1, 0])


def test_nonmembers_and_aliases_cannot_change_exact_normalizers():
    groups = np.array([[4, 4, 4, 2, -1]])
    native = np.array([[1, 3, 24, 6, 31]], np.float32)
    base = np.array([[8.0, 9.0, 122.0, 0.0, 119.0]])
    inc = np.ones_like(native)
    x = SimpleNamespace(groups=groups, native=native, base=base)
    mask = np.array([[1, 1, 0, 1, 0]], bool)
    params = (0.5, 0.125, 0)
    z = replay.contextual(x, inc, params, mask)
    assert np.array_equal(z[~mask], [0.0, 0.0])
    shifted = base + inc - 0.125 * prior.BETA * native.astype(float)
    assert np.allclose(z[:, 3], shifted[:, 3])
    assert np.allclose(np.exp(z[:, :2]).sum(), np.exp(shifted[:, :2]).sum())
    assert np.allclose(z[0, 1] - z[0, 0], 1 - prior.BETA)


def test_same_sid_of_another_owner_is_not_common():
    db = SimpleNamespace(sid=np.array([[4, 1, -1], [10, 4, 2]]))
    owner = np.array([0, 1, 0, 1, 1])
    sid = np.array([2, 1, 4, -1, 4])
    hit, col = prior.common(owner, sid, db)
    assert np.array_equal(hit, [False, False, True, False, True])
    assert np.array_equal(col[hit], [0, 1])
