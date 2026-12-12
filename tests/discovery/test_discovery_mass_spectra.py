"""Physical alignment, channel isolation, role custody and fail-closed publication."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import mass_grid, panel_spectra, refit_spectra
from scripts.discovery import mass_spectra as release
from scripts.discovery import mass_spectra_issue as issue


@pytest.fixture
def inputs(monkeypatch):
    # Two scans of #1 and one of #2. One merged peak becomes two, two become one.
    batch = panel_spectra.TrainingBatch(
        scan=np.array([0, 2, 1], np.uint32),
        mol_id=np.array([1, 1, 2], np.uint32),
        precursor_mz=np.full(3, 250.0),
        adduct_id=np.zeros(3, np.int16),
        lib_id=np.zeros(3, np.int8),
        domain_id=np.zeros(3, np.int8),
        high_res=np.ones(3, bool),
        owner_offsets=np.array([0, 2, 3], np.int64),
        ce=np.full((3, 6), np.nan, np.float32),
        peak_off=np.array([0, 1, 2, 4], np.int64),
        mz=np.array([99.996, 100.005, 59.009, 59.011]),
        intensity=np.ones(4, np.float32),
        _vocab=("[M+H]+",),
    )
    ptr = np.array([0, 2, 5], np.int64)
    ids = np.array([5000, 44000, 2950, 2951, 59000], np.int32)
    values = np.array([0.8, 0.6, 0.36, 0.48, 0.8], np.float32)
    old = refit_spectra.Spectra(
        *(v.tobytes() for v in (batch.owners, batch.owner_offsets, batch.scan, ptr, ids, values)), "base"
    )
    groups = dict(fit=np.array([[0, 1], [2, 1]], np.uint32), receiver=np.array([[1, 2]], np.uint32))
    grid = np.arange(1, 32768, dtype=np.float64) * 0.02
    for v in (*vars(batch).values(), grid):
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
    monkeypatch.setattr(release, "EXPOSURE", {k: release._sha(a) for k, a in groups.items()})
    monkeypatch.setattr(mass_grid, "PIN", "a" * 64)
    return groups, batch, old, grid


def test_csr_block_alignment_and_local_power(inputs):
    _, batch, old, grid = inputs
    p, i, v, n, power = issue.encode(batch, old, 0, grid)
    np.testing.assert_array_equal(p, [0, 3, 5])
    np.testing.assert_array_equal(i, [4999, 5000, 44000, 2950, 59000])
    np.testing.assert_array_equal(n, [[1, 2], [2, 1]])
    np.testing.assert_allclose(power, [[0.64, 0.64], [0.36, 0.36]], atol=1e-7)
    np.testing.assert_array_equal(v[[2, 4]], old.values[[1, 4]])
    last = replace(
        batch,
        **{
            k: a[2:]
            for k, a in vars(batch).items()
            if isinstance(a, np.ndarray) and k not in ("owner_offsets", "peak_off")
        },
        owner_offsets=np.array([0, 1]),
        peak_off=np.array([0, 2]),
    )
    q, j, w, *_ = issue.encode(last, old, 1, grid)
    np.testing.assert_array_equal(q, [0, 2])
    np.testing.assert_array_equal(j, i[3:])
    np.testing.assert_array_equal(w, v[3:])


def test_detect_normalized_substitution_and_channel_budget(inputs):
    _, _, old, _ = inputs
    before = old.indptr, old.indices, old.values
    altered = old.indices.copy()
    altered[-1] += 1
    with pytest.raises(ValueError, match="non-mass"):
        issue.compare(before, (old.indptr, altered, old.values))
    changed = old.values.copy()
    changed[0] += 3e-6
    with pytest.raises(ValueError, match="power"):
        issue.compare(before, (old.indptr, old.indices, changed))
    excessive = np.array([0, 129]), np.arange(129, dtype=np.int32), np.full(129, 129**-0.5, np.float32)
    with pytest.raises(ValueError, match="occupancy"):
        issue.compare(excessive, excessive)


def test_binding_and_role_exposure(inputs, tmp_path):
    groups, batch, old, grid = inputs
    with pytest.raises(ValueError, match="scan binding"):
        issue.encode(replace(batch, scan=batch.scan[::-1]), old, 0, grid)
    with pytest.raises(ValueError, match="role exposure"):
        issue.build(tmp_path, dict(groups, receiver=groups["fit"]), [batch], old, grid)


def test_signed_readers_are_independent(tmp_path, inputs, monkeypatch):
    groups, batch, old, grid = inputs
    result = issue.build(tmp_path, groups, [batch], old, grid)
    assert result["fit"]["grew"] == result["receiver"]["shrank"] == 1
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "FIT", result["fit"]["sha256"])
    monkeypatch.setattr(release, "RECEIVER", result["receiver"]["sha256"])
    fit = release.load_fit()
    np.testing.assert_array_equal(fit.scan, [0, 2])
    with pytest.raises(ValueError):
        fit.indices.flags.writeable = True
    with pytest.raises(ValueError, match="role"):
        release._open(tmp_path / "fit", release.FIT, "receiver")
    (tmp_path / "fit" / "values").write_bytes(b"changed")
    with pytest.raises(ValueError, match="column"):
        release.load_fit()
    np.testing.assert_array_equal(release.load_receiver().scan, [1])
    monkeypatch.setattr(mass_grid, "PIN", "b" * 64)
    with pytest.raises(ValueError, match="unexpected"):
        release.load_receiver()


def test_issue_is_atomic_and_refuses_overwrite(tmp_path, inputs, monkeypatch):
    groups, batch, old, grid = inputs
    monkeypatch.setattr(release, "ROOT", tmp_path / "release")
    monkeypatch.setattr(mass_grid, "load", lambda: grid)
    monkeypatch.setattr(issue.energy_moments_issue, "roles", lambda: groups)
    monkeypatch.setattr(refit_spectra, "load", lambda: old)
    monkeypatch.setattr(panel_spectra, "TrainingSpectra", lambda: [])
    with pytest.raises(ValueError, match="incomplete"):
        issue.issue()
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(panel_spectra, "TrainingSpectra", lambda: [batch])
    result = issue.issue()
    path = release.ROOT / "fit" / "indices"
    assert not (path.stat().st_mode & 0o222)
    with pytest.raises(ValueError, match="existing"):
        issue.issue()
    path.unlink()
    path.symlink_to(release.ROOT / "receiver" / "indices")
    with pytest.raises(ValueError, match="invalid spectral"):
        release._open(release.ROOT / "fit", result["fit"]["sha256"], "fit")
