import numpy as np

from casmi.inverse import completion_shift as shift
from scripts.discovery import site_choice


def test_incremental_relocations_match_fresh_graph_projections():
    atoms = np.zeros((5, 9), np.int8)
    atoms[:, 2] = [3, 2, 2, 2, 3]
    edges = np.array([[i, i + 1] for i in range(4)], np.uint8)
    state = np.zeros((4, 3), np.int8)
    state[:, 0] = 1
    q = np.random.default_rng(1).normal(size=(2, 2048)).astype(np.float32)
    users = np.array([1, 0])
    tags, encoded, score = shift.expand(atoms, edges, state, q, users)
    assert len(tags) == 1 + 4 * 3
    for j, v in enumerate(encoded):
        e = edges.copy()
        x = atoms.copy()
        if j:
            pos, side, dest = shift.decode(v)
            old = e[pos, side]
            e[pos, side] = dest
            x[old, 2] += 1
            x[dest, 2] -= 1
        k, _, s = shift.expand(x, e, state, q, users)
        assert k[0] == tags[j]
        np.testing.assert_allclose(s[0], score[j])
        bits = site_choice._bits(x, e, state, x[:, 2].astype(np.int64))
        np.testing.assert_allclose(score[j], q[users][:, bits].sum(1) / np.sqrt(len(bits)), atol=1e-6)


def test_excludes_ring_relocations_and_disconnected_sources():
    atoms = np.zeros((4, 9), np.int8)
    atoms[:, 2] = 2
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], np.uint8)
    state = np.ones((4, 3), np.int8)
    q = np.zeros((1, 2048), np.float32)
    users = np.zeros(1, np.int64)
    assert len(shift.expand(atoms, edges, state, q, users)[0]) == 1
    state[:, 2] = 0
    assert len(shift.expand(atoms, edges[:2], state[:2], q, users)[0]) == 1
