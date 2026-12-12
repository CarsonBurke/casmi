"""Independent checks of recurrence, acquisition direction and role isolation."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import panel_spectra, refit_spectra
from scripts.discovery import recurrence_spectra as release
from scripts.discovery import recurrence_spectra_issue as issue
from scripts.discovery import refit_spectra_features as raw


def fixture():
    x = np.r_[np.arange(20.0, 150.0), 200.0, 201.0, 201.0001]
    n = len(x)
    ce = np.full((4, 6), np.nan, np.float32)
    ce[:, 0] = [10, 20, 30, 40]
    intensity = np.ones((4, n), np.float32)
    intensity[:, -3:] = 0.0001
    intensity[:2, 0] = (5, 1)
    mz = np.tile(x, (4, 1))
    mz[1:, -2:] += np.arange(1, 4)[:, None]
    case = panel_spectra.TrainingBatch(
        scan=np.array([0, 2, 3, 1], np.uint32),
        mol_id=np.array([5, 5, 5, 9], np.uint32),
        precursor_mz=np.full(4, 380.0),
        adduct_id=np.array([0, 0, 1, 0], np.int16),
        lib_id=np.zeros(4, np.int8),
        domain_id=np.zeros(4, np.int8),
        high_res=np.ones(4, bool),
        ce=ce,
        owner_offsets=np.array([0, 3, 4], np.int64),
        peak_off=np.arange(5, dtype=np.int64) * n,
        mz=mz.ravel(),
        intensity=intensity.ravel(),
        _vocab=("[M+H]+", "[M+Na]+"),
    )
    return case, original(case)


def original(batch):
    cols = (batch.owners, batch.owner_offsets, batch.scan, *raw.encode(batch))
    return refit_spectra.Spectra(
        *(
            np.ascontiguousarray(c, dtype=t).tobytes()
            for c, t in zip(cols, refit_spectra.TYPES.values(), strict=True)
        ),
        "ref",
    )


def test_retains_raw_and_rejects_self_pairs_including_same_scan_multiple_peaks():
    batch, old = fixture()
    ptr, idx, val, _ = issue.encode(batch, old, 0)
    for i in range(2):
        src = slice(*old.indptr[i : i + 2])
        dst = slice(*ptr[i : i + 2])
        oldidx = old.indices[src]
        selected = np.searchsorted(idx[dst], oldidx)
        np.testing.assert_array_equal(idx[dst][selected], oldidx)
        np.testing.assert_array_equal(val[dst][selected], old.values[src])
    assert len(idx[dst]) == len(oldidx)
    ids = idx[: ptr[1]]
    assert 10000 in ids and 10000 not in old.indices[: old.indptr[1]]
    assert 10050 not in ids
    w = np.sqrt(batch.intensity.reshape(4, -1)[:3].astype(float))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    p = np.array([0.25, 0.25, 0.5])
    joint = p[:, None] * p[None, :]
    np.fill_diagonal(joint, 0)
    true = (joint * w[:, -3, None]).sum() / (joint * w.sum(1)[:, None]).sum()
    fine_power = np.sum(old.values[: old.indptr[1]][old.indices[: old.indptr[1]] < raw.BASE[1]] ** 2)
    assert val[np.searchsorted(ids, 10000)] ** 2 == pytest.approx(true * fine_power, rel=2e-6)


def test_ce_and_adduct_dependence_are_separate_and_signed():
    batch, old = fixture()
    p, c, d = issue.coefficients(batch, raw._adducts(batch._vocab))
    np.testing.assert_allclose(p, [0.25, 0.25, 0.5, 1])
    np.testing.assert_allclose(c, [-0.5, 0.5, 0, 0])
    np.testing.assert_allclose(d, [-0.25, -0.25, 0.5, 0])
    ce = batch.ce.copy()
    ce[:2] = ce[:2][::-1]
    flip = replace(batch, ce=ce)

    def moments(x, base):
        p, i, v, _ = issue.encode(x, base, 0)
        t = np.zeros(4096)
        keep = (i >= 65536) & (np.arange(len(i)) < p[1])
        t[i[keep] - 65536] = v[keep]
        return t.reshape(2, -1)

    before = moments(batch, old)
    after = moments(flip, original(flip))
    assert before[0, 20] < 0 and before[1, 20] < 0
    np.testing.assert_allclose(after[0], -before[0])
    np.testing.assert_allclose(after[1], before[1])


def test_incomplete_measurement_or_mismatched_axis_rejected():
    batch, old = fixture()
    with pytest.raises(ValueError):
        issue.encode(replace(batch, scan=batch.scan[::-1]), old, 0)
    with pytest.raises(ValueError):
        issue.encode(replace(batch, adduct_id=batch.adduct_id + 7), old, 0)


def test_signed_disjoint_loader_rejects_corruption(tmp_path, monkeypatch):
    batch, old = fixture()
    groups = {"fit": np.array([[0, 5], [2, 5], [3, 5]], np.uint32), "receiver": np.array([[1, 9]], np.uint32)}
    for role, rows in groups.items():
        monkeypatch.setitem(release.EXPOSURE, role, release._sha(rows))
    stats = issue.build(tmp_path, groups, [batch], old)
    paths = {}
    for role, rows in groups.items():
        pin = stats[role]["sha256"]
        x = release._open(tmp_path / role, pin, role)
        paths[role] = x
        assert x.width == 69632 and x.for_fit(rows) is x
        assert len(x) == 1 and not x.indices.flags.writeable
        with pytest.raises(ValueError):
            release._open(tmp_path / role, pin, "fit" if role == "receiver" else "receiver")
    (tmp_path / "receiver" / "values").write_bytes(b"")
    with pytest.raises(ValueError):
        release._open(tmp_path / "receiver", stats["receiver"]["sha256"], "receiver")
    x = release._open(tmp_path / "fit", stats["fit"]["sha256"], "fit")
    assert x.sha256 == paths["fit"].sha256
