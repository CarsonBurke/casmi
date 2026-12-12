import numpy as np
import pytest

from casmi.models.inverse import selection_capture as active


def test_register_census():
    flags = np.array([2, 4, 6, 7, 4, 3, 6, 2], np.uint8)
    off = np.array([0, 5, 8])
    reps = np.array([4, 3])
    banned = np.array([1, 6])
    assert active.omissions(off, reps, flags, banned).tolist() == [[1, 0, 1], [1, 0, 0]]
    with pytest.raises(ValueError):
        active.omissions(off, reps, flags, banned[::-1])


def test_population_control():
    a = np.array([[1, 4, 2], [3, 2, 1], [0, 0, 4]])
    hidden = active.coincidence(a)
    assert np.array_equal(hidden, active.coincidence(a[:, [1, 0, 2]]))
    assert hidden[2] == 0 and hidden[0] > 0
    q = np.array([0.8, 0.15, 0.05])
    d = active.relative(hidden, hidden.sum(), np.log(q))
    assert q @ np.exp(d) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        active.coincidence(a[:, :2])
    with pytest.raises(ValueError):
        active.coincidence(np.array([[1, 1, 0]]))


def test_priced_support():
    n = np.array([4, 10])
    totals = np.array([14, 4, 6])
    counts = np.array([[1, 0, 1], [0, 1, 0]])
    hidden = active.coincidence(counts)
    z = np.full((1, 256), -np.inf)
    live = [0, 1, 128, 129]
    z[0, live] = np.arange(4.0)
    g = np.full_like(z, -1, dtype=int)
    g[0, live] = [0, 1, 0, 1]
    size = np.log(n[g])
    prior = dict(
        base=z,
        size=z + size,
        tilt=z + size + 3.0,
        formula=z + size + 2.0,
        replace=z + size + 1.0,
        natural=z + np.log(4.0),
    )
    out = active.apply(g, prior, totals, counts, hidden)
    for arm, inc in (("density", 3.0), ("aggregate", 2.0), ("replace", 1.0)):
        assert np.allclose(out[arm], z + inc)
    for arm in active.SOURCE_ARMS:
        assert np.array_equal(out[arm][:, :128], z[:, :128])
    for v in out.values():
        assert np.array_equal(np.isfinite(v), np.isfinite(z))
    assert np.allclose(out["density_capture"], out["capture"] + 3.0)
