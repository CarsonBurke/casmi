from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import selection_density as model
from scripts.discovery import selection_admit_counts as release


def fixture():
    grid = SimpleNamespace(
        mass=np.array([11.0, 23.0, 34.0, 45.0]),
        formula=np.ones((4, 16), np.int16),
        off=np.array([0, 2, 4, 5, 6]),
        reps=np.array([2, 1, 1, 1]),
    )
    flags = np.array([8, 14, 2, 14, 0, 2], np.uint8)
    return grid, flags, np.array([2, 3])


def test_density_local_and_global():
    table = release.measure(*fixture())
    assert table.counts.tolist() == [[2, 2, 1], [0, 0, 0], [1, 0, 0], [1, 0, 1]]
    assert table.totals.tolist() == [4, 2, 2]
    assert np.allclose(table.dense(), np.log([4.0, 1.0, 1.0, 3.0]))
    assert np.allclose(table.offset(np.array([0, -1, 0, 3])), np.log([4.0, 1.0, 4.0, 3.0]))
    assert np.isclose(table.counts[:, 0] @ np.exp(table.dense()), 12.0)
    with pytest.raises(ValueError):
        table.offset(np.array([-2]))
    with pytest.raises(ValueError):
        table.offset(np.array([4]))


def test_density_withdrawal():
    grid, flags, denied = fixture()
    old = release.measure(grid, flags, denied)
    flags[denied] = 14
    new = release.measure(grid, flags, denied)
    assert np.array_equal(new.counts, old.counts)
    with pytest.raises(ValueError):
        release.measure(grid, flags, denied[::-1])


def test_portable_identity(tmp_path):
    x = fixture()
    table = release.measure(*x)
    path = tmp_path / "counts.npz"
    table.save(path)
    sha = release.digest(path)
    restored = model.load(path, sha, x[0])
    assert np.array_equal(restored.dense(), table.dense())
    with pytest.raises(ValueError):
        model.load(path, "0" * 64, x[0])
    x[0].mass[1] = 44.0
    with pytest.raises(ValueError):
        model.load(path, sha, x[0])
