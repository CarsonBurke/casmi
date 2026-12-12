"""Training-only reciprocal intensity supervision."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v33 import response_intensity as target
from scripts.v33.ion_teacher_features import Observations, _peaks, presence_labels


def fixture(rows):
    n = len(rows)
    ids = np.arange(n, dtype=np.int64)
    sp = SimpleNamespace(
        mz=np.concatenate([np.asarray(m, np.float64) for m, _ in rows]),
        w=np.concatenate([np.asarray(w, np.float32) for _, w in rows]),
        off=np.r_[0, np.cumsum([len(m) for m, _ in rows])],
        precursor_mz=np.full(n, 300.0),
    )
    q = Observations(
        *_peaks(
            ids, sp.off, sp.mz, sp.w, sp.precursor_mz, np.ones(n, np.int64), np.full((n, 6), 25, np.float32)
        )
    )
    y = presence_labels(ids, q.off, q.mz, sp.off, sp.mz, sp.w)
    return ids, q, y, sp


@pytest.mark.slow(reason="Numba compiles sorted ion joins on first use")
def test_observed_ratios_reverse_and_ignore_held_or_precursor():
    a = ([50, 90, 299], [2, 1, 100])
    b = ([50, 90, 299], [1, 2, 200])
    ids, q, y, sp = fixture([a, b, a, b])
    # A target calculation must not inspect a held scan after the observation check.
    sp.w[sp.off[2] :] = np.nan
    r, v, mirror, exc, *_ = target.labels(ids, np.array([2, 0]), q, y, sp)
    np.testing.assert_allclose(r, np.log(4) * np.array([1, -1, -1, 1, 0, 0, 0, 0]), atol=1e-6)
    np.testing.assert_array_equal(v, np.arange(8) < 4)
    assert mirror.tolist() == [2, 3, 0, 1, -1, -1, -1, -1] and not exc.any()
    assert r.dtype == np.float32 and v.dtype == bool


def test_many_to_one_and_duplicate_are_invalid_on_both_sides():
    ids, q, y, sp = fixture([([50, 50.001, 88, 88], [1, 2, 1, 1]), ([50, 88], [1, 2])])
    r, v, _, exc, *_ = target.labels(ids, np.array([3]), q, y, sp)
    assert not v.any() and not r.any() and exc.tolist() == [2, 4, 0]
    with pytest.raises(ValueError, match="Mismatch"):
        target.labels(ids, np.array([3]), q, y * 0, sp)


def test_matches_include_other_below_top48_with_tic_over_all_eligible_peaks():
    ids, q, y, sp = fixture([([50, 70], [2, 1]), (np.arange(50, 99), [0.01] + [1] * 48)])
    r, v, m, *_ = target.labels(ids, np.array([1]), q, y, sp)
    assert q.mz[2] == 51 and v[0] and m[0] == -1 and r[0] == 5
    assert v[1] and r[1] == pytest.approx(np.log((1 / 5) * (48 + 0.01**2)))


def test_ppm_zero_weight_and_directional_boundary():
    ids, q, y, sp = fixture(
        [([50, 200, 250], [1, 1, 1]), ([50, 50.001, 200.0059, 250.0075001], [0, 2, 1, 1])]
    )
    r, v, m, exc, *_ = target.labels(ids, np.array([4]), q, y, sp)
    assert v.tolist() == [True, True, False, True, True, False]
    assert exc.tolist() == [0, 1, 0]
    assert np.isfinite(r).all()


def test_files_are_bound_and_no_overwrite(tmp_path):
    out = tmp_path / "bundle"
    x = np.asarray([0.5, 0], dtype=np.float32)
    result = json.loads(target.issue(out, x, x > 0, {}))
    assert result == json.loads((out / "receipt.json").read_text())
    for name in ("valid.npy", "ratio.npy"):
        assert result["files"][name] == target._sha(out / name)
    with pytest.raises(ValueError, match="exists"):
        target.issue(out, x, x > 0, {})
