import numpy as np
import pytest

from casmi.models.inverse import convergent_rank as rank


def test_shared_products_and_singleton():
    req = dict(eq=np.arange(2), sid=np.array([42, 41]), skeleton=np.array([1, 2]), score=np.array([3.0, 2.0]))
    candidates = dict(
        path=np.array([0, 2, 4, 5, 5]),
        request=np.array([0, 1, 1, 0, 1]),
        legal=np.array([2, 3]),
        counts=np.array([[2], [2], [1], [0]]),
        opportunity=np.array([[5 / 6], [5 / 6], [1 / 3], [0.0]]),
        previous=np.array([-1, -1, 2, 0]),
    )
    out, meta = rank.contributions(candidates, req, np.array([0.75]))
    assert meta == dict(pairs=2, independent=1, repeated=2, fallback=1)
    assert np.allclose(out["mass"], [5 / 6, 5 / 6, 1 / 3, 0.75])
    assert np.allclose(out["shared"], [0.5, 0.5, 0, 0])
    assert np.allclose(np.exp(out["partition"]), [1, 1, 1 / 3, 0.75])
    candidates["previous"][-1] = -1
    with pytest.raises(ValueError, match="without native"):
        rank.contributions(candidates, req, np.array([0.75]))


def test_tied_representatives_use_lower_id():
    choose = rank.best(
        np.array([0, 0, 1]), np.array([2, 2, 1]), np.array([0.5, 0.5, 1.0]), np.array([42, 41, 37])
    )
    assert np.array_equal(choose, [1, 2])
