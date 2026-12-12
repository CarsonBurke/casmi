import numpy as np

from scripts.discovery import valence_indexed as indexed


def test_molecule_with_both_routes_and_training_pad():
    atoms = np.zeros((3, 9), np.int8)
    atoms[:, 2] = [3, 2, 3]
    edges = np.array([[0, 1], [1, 2]], np.uint8)
    flags = np.zeros((2, 3), np.int8)
    flags[:, 0] = 1
    z = np.int64(6) + (16 << 8) + (atoms[:, 2].astype(np.int64) << 13)
    keys = np.zeros(128, np.uint64)
    counts = np.zeros((128, 2), np.int32)
    indexed.law.contexts(z, edges, flags[:, 0], keys, counts, 0, True, np.empty(0))
    out = np.zeros((3, indexed.D), np.float32)
    indexed.neighborhoods(
        np.array([0, 3]),
        atoms,
        np.array([0, 2]),
        edges,
        flags,
        keys,
        counts,
        np.arange(3, dtype=np.uint8),
        np.array([0, 3]),
        out,
    )
    assert np.allclose(out[:, 0], [np.log(2), 0, np.log(1.5)])
    assert indexed.map_keys(np.array([3, 4, 5]), np.array([[4, -2, 5, 3]])).tolist() == [[1, -1, 2, 0]]
