"""Synthetic measurement bags and temporary role receipts only."""

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import energy_moments as m
from scripts.discovery import energy_moments_issue as issue
from scripts.discovery import refit_spectra_features as base
from scripts.discovery.panel_spectra import TrainingBatch


def sample(ce=(10, 30), owners=None):
    n = len(ce)
    ids = np.array(owners if owners is not None else [2] * n, np.uint32)
    t = np.full((n, 6), np.nan, np.float32)
    t[:, 0] = ce
    return TrainingBatch(
        scan=np.arange(n, dtype=np.uint32),
        mol_id=ids,
        owner_offsets=np.r_[0, np.flatnonzero(np.diff(ids)) + 1, n].astype(np.int64),
        precursor_mz=np.full(n, 200.0),
        adduct_id=np.zeros(n, np.int16),
        domain_id=np.ones(n, np.int8),
        lib_id=np.zeros(n, np.int8),
        high_res=np.ones(n, bool),
        ce=t,
        peak_off=np.arange(n + 1, dtype=np.int64) * 2,
        mz=np.column_stack((50.0 + np.arange(n), np.full(n, 200.0))).ravel(),
        intensity=np.tile(np.array([3.0, 1.0], np.float32), n),
        _vocab=("[M+H]+", "[M-H]-", "[M+2H]2+"),
    )


def dense(x):
    (p, i, v), _, _ = issue.encode(x)
    a = np.zeros((len(p) - 1, m.WIDTH))
    a[np.repeat(np.arange(len(a)), np.diff(p)), i] = v
    return a


def test_pairing_restored_by_additive_channel():
    a = sample()
    b = replace(a, ce=a.ce[::-1].copy())
    for u, v in zip(base.encode(a), base.encode(b), strict=True):
        np.testing.assert_array_equal(u, v)
    expected = np.zeros((1, 4096))
    expected[:, [50, 2048 + 150, 51, 2048 + 149]] = np.array([-1, -1, 1, 1]) * np.sqrt(0.75) * 0.25
    np.testing.assert_allclose(dense(a), expected)
    np.testing.assert_array_equal(dense(a), -dense(b))
    np.testing.assert_array_equal(
        dense(a), dense(replace(a, intensity=a.intensity * np.array([1, 1, 3, 3], np.float32)))
    )
    np.testing.assert_array_equal(dense(a), dense(replace(a, lib_id=np.array([1, 2], np.int8))))


@pytest.mark.parametrize("field", ("domain_id", "adduct_id", "high_res"))
def test_only_within_stratum(field):
    a = sample()
    x = getattr(a, field).copy()
    x[0] = 1 - x[1]
    assert not dense(replace(a, **{field: x})).any()


def test_stepped_missing_and_unvaried_are_not_evidence():
    a = sample((0, np.nan, 30, 30, 50, 30))
    a.ce[4, 1] = 80
    a.ce[5, 1] = 30
    c, kind, active = issue.coefficients(a)
    np.testing.assert_array_equal(kind, [0, 0, 1, 1, 2, 1])
    assert not c.any() and not active.any() and not dense(a).any()
    b = sample((10, 20, 45))
    b.mz[:] = np.tile([50.0, 200.0], 3)
    assert issue.coefficients(b)[2][0] and not dense(b).any()


def test_centering_per_adduct_and_invariance_to_units():
    a = sample((10, 20, 40, 90, 30, 5))
    a.adduct_id[:] = [0, 0, 1, 1, 0, 2]
    c, _, _ = issue.coefficients(a)
    np.testing.assert_allclose(c, np.array([-0.5, 0, -25 / 65, 25 / 65, 0.5, 0]) / (1 + 50 / 65))
    b = replace(a, ce=a.ce.copy())
    b.ce[b.adduct_id == 1] *= 3
    np.testing.assert_array_equal(dense(a), dense(b))


def test_coalescing_precursor_attenuation_and_charge():
    a = sample()
    a.mz[:] = [49.5, 50.3, 60.0, 200.0]
    y = dense(a)[0]
    assert y[50] == pytest.approx(-0.25)
    assert y[200] == pytest.approx(0.025)
    assert y[2048 + 150] == pytest.approx(-0.25 * np.sqrt(0.25))
    assert y[2048 + 151] == pytest.approx(-0.25 * np.sqrt(0.75))
    b = replace(a, adduct_id=np.full(2, 2, np.int16))
    z = dense(b)[0]
    assert z[200] == pytest.approx(0.125)
    assert z[2048 + 301] == pytest.approx(-0.25 * np.sqrt(0.75))
    assert z[2048 + 280] == pytest.approx(0.25 * np.sqrt(0.75))


def test_random_direct_reference():
    state = np.random.default_rng(234)
    a = sample(tuple(state.integers(10, 50, 26)), np.repeat([2, 3], 13))
    a.mz[:] = state.uniform(44, 205, len(a.mz))
    a.intensity[:] = state.uniform(0.1, 200, len(a.mz))
    a.adduct_id[:] = state.integers(0, 3, len(a))
    a.high_res[:] = state.integers(0, 2, len(a))
    ref = np.zeros((2, 4096))
    for i, k in enumerate((2, 3)):
        coeff = np.zeros(len(a))
        for adj in range(3):
            for flag in (False, True):
                keep = (a.mol_id == k) & (a.adduct_id == adj) & (a.high_res == flag)
                if keep.any():
                    e = a.ce[keep, 0].astype(float)
                    coeff[keep] = (e - e.mean()) / e.mean()
        coeff /= abs(coeff).sum()
        for s in np.flatnonzero(coeff):
            charge = 2 if a.adduct_id[s] == 2 else 1
            j = slice(a.peak_off[s], a.peak_off[s + 1])
            y = np.zeros(4096)
            for mz, v in zip(a.mz[j], a.intensity[j].astype(float), strict=True):
                y[int(mz + 0.5)] += v * (0.04 if charge == 1 and mz > 199.45 else 1)
                d = (200.0 - mz) * charge
                if d > 0.55:
                    y[2048 + int(d + 0.5)] += v
            ref[i] += 0.5 * coeff[s] * np.sqrt(y / a.intensity[j].astype(float).sum())
    np.testing.assert_allclose(dense(a), ref, atol=1e-8)
    assert np.all(np.linalg.norm(ref, axis=1) <= 0.5)


@pytest.mark.parametrize("bad", ("adduct_id", "intensity", "peak_off", "owner_offsets"))
def test_malformed_measured_rows(bad):
    a = sample()
    getattr(a, bad)[0] = -1
    with pytest.raises(ValueError, match="geometry"):
        issue.encode(a)


def test_split_loader_owns_only_requested_role(tmp_path, monkeypatch):
    x = sample((10, 20, 40, 30, 10), (1, 2, 2, 3, 3))
    rows = np.column_stack([x.scan, x.mol_id])
    pairs = {"fit": rows[x.mol_id != 2], "receiver": rows[x.mol_id == 2]}
    stats = issue.build(tmp_path, pairs, [x])
    monkeypatch.setattr(m, "ROOT", tmp_path)
    for role, ids in pairs.items():
        monkeypatch.setattr(m, role.upper() + "_PAIRS", m._sha(ids))
        monkeypatch.setattr(m, role.upper(), stats[role]["sha256"])
        out = m.load().for_fit(ids)
        expected = dense(x)[np.isin(x.owners, out.owners)]
        assert not out.values.flags.writeable
        z = np.zeros_like(expected)
        z[np.repeat(np.arange(len(z)), np.diff(out.indptr)), out.indices] = out.values
        np.testing.assert_array_equal(z, expected)
        np.testing.assert_array_equal(abs(z * out.sign[:, None]), abs(z))
    p = tmp_path / "receiver" / "values"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="file"):
        m.load().for_fit(pairs["receiver"])
    assert len(m.load().for_fit(pairs["fit"])) == 2
    for bad in (rows, rows[:2], rows[::-1], pairs["fit"][::-1], pairs["fit"].astype(float)):
        with pytest.raises(ValueError):
            m.load().for_fit(bad)
    receipt = tmp_path / "fit" / "receipt.json"
    info = json.loads(receipt.read_text())
    info["role"] = "receiver"
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="receipt"):
        m.load().for_fit(pairs["fit"])


def test_norm_bound_and_duplicate_columns():
    x = sample()
    owners = x.owners
    v = m.Moments(owners, np.array([0, 2]), np.array([3, 4]), np.array([-0.25, 0.25]), m._sign(owners), "")
    m._validate(v, owners)
    for broken in (
        replace(v, sign=-v.sign),
        replace(v, indices=np.array([3, 3])),
        replace(v, indices=np.array([3, 4096])),
        replace(v, values=np.array([0.3, 0.5])),
    ):
        with pytest.raises(ValueError):
            m._validate(broken, owners)
