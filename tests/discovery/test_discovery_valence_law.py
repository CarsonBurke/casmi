import numpy as np

from scripts.discovery import valence_law as law


def test_radius_and_training_side_do_not_cross():
    keys = np.zeros(256, np.uint64)
    counts = np.zeros((256, 2), np.int32)
    z = np.array([6, 6, 7, 6, 8], np.int64)
    e = np.array([[0, 1], [1, 2], [2, 3], [3, 4]], np.int64)
    o = np.array([1, 2, 1, 1], np.int64)
    values = np.zeros(law.WIDTH, np.float32)
    law.contexts(z, e, o, keys, counts, 1, True, values)

    def read(atoms, edges, side):
        law.contexts(atoms, edges, o, keys, counts, side, False, values)
        return values[1 : 1 + law.DEPTH * law.TERMS].reshape(law.DEPTH, law.TERMS).copy()

    local = read(z, e, 1)
    assert np.allclose(read(z[::-1].copy(), len(z) - 1 - e, 1), local)
    assert not local[:, 2].any() and (read(z, e, 0)[:, 2] == 5).all()
    assert np.allclose(read(z, e, 2)[:, 0], np.log1p(0.5))
    changed = z.copy()
    changed[-1] = 16
    assert read(changed, e, 1)[-1, 2] == 5
