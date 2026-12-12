from types import SimpleNamespace

import numpy as np

from scripts.discovery import head_contest as h


def test_ambiguous_matches_count_once():
    z = h.observed(
        np.array([51.0, 51.0, 51.0, 72.0]),
        np.array([0, 1, 1, 1]),
        np.array([1, 1, 2, 3], np.uint64),
        np.array([72.0, 51.0, 52.00783, 81.0]),
        np.array([0.1, 0.2, 0.3, 0.4]),
        np.ones(4, bool),
        3,
    )
    assert np.allclose(z["explained"], [0.5, 0.6, 0])
    assert z["changed_any"].tolist() == [False, True, False]
    assert z["strong"].tolist() == [0, 1, 0]
    assert z["opposed"].tolist() == [0, 0, 2]


def test_zero_bridges_and_permuted_drawing():
    g = SimpleNamespace(atom_off=np.array([0, 0, 2, 4, 5]), atom=np.array([1, 2, 2, 1, 4]))
    b = SimpleNamespace(
        offsets=np.array([0, 0, 1, 2, 2]),
        mass=np.array([[20.0, 30.0], [30.0, 20.0]]),
        u=np.array([0, 0]),
        v=np.array([1, 1]),
    )
    base, mass, _, code = h.inventory(np.array([1, 2, 3]), g, b)
    assert np.array_equal(base["side"], [1, 1, 0])
    assert np.array_equal(base["environment"], [1, 1, 0])
    assert mass.tolist() == [20, 30, 30, 20]
    assert np.array_equal(code[:2], code[2:][::-1])
