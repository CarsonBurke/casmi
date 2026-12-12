"""Measured-scan geometry, synthetic bags and temporary signed releases only."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import energy_moments_issue, refit_spectra_features
from scripts.discovery import scan_rows as m
from scripts.discovery import scan_rows_issue as issue
from scripts.discovery.panel_spectra import TrainingBatch


def sample(peaks, *, owners=None, power=None):
    n = len(peaks)
    ids = np.array([1] * n if owners is None else owners, np.uint32)
    mass = np.concatenate([np.array(p, np.float64) for p in peaks])
    ce = np.full((n, 6), np.nan, np.float32)
    ce[:, 0] = (1 + np.arange(n)) * 10
    x = TrainingBatch(
        scan=np.arange(n, dtype=np.uint32),
        mol_id=ids,
        owner_offsets=np.r_[0, np.flatnonzero(np.diff(ids)) + 1, n].astype(np.int64),
        precursor_mz=np.full(n, 300.0),
        adduct_id=np.zeros(n, np.int16),
        domain_id=np.ones(n, np.int8),
        lib_id=np.zeros(n, np.int8),
        high_res=np.ones(n, bool),
        ce=ce,
        peak_off=np.r_[0, np.cumsum([len(p) for p in peaks])].astype(np.int64),
        mz=mass,
        intensity=np.ones(len(mass), np.float32) if power is None else np.asarray(power, np.float32),
        _vocab=("[M+H]+", "[M-H]-", "[M+2H]2+"),
    )
    for a in vars(x).values():
        if isinstance(a, np.ndarray):
            a.flags.writeable = False
    return x


def dense(x):
    p, i, v, _ = issue.encode(x)
    a = np.zeros((len(p) - 1, m.WIDTH))
    a[np.repeat(np.arange(len(a)), np.diff(p)), i] = v
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-7)
    return a


def test_nonidentifiability_from_pooled_and_first_energy_moments():
    x = sample([(60, 90), (140, 180), (140, 180), (60, 90)])
    y = sample([(60, 180), (90, 140), (90, 140), (60, 180)])
    for a, b in zip(refit_spectra_features.encode(x), refit_spectra_features.encode(y), strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(energy_moments_issue.encode(x)[0], energy_moments_issue.encode(y)[0], strict=True):
        np.testing.assert_array_equal(a, b)
    assert not len(energy_moments_issue.encode(x)[0][1])
    left, right = dense(x), dense(y)
    np.testing.assert_array_equal(left.mean(0), right.mean(0))
    # The two centered outer products differ on the physically observed pair.
    for rows, expected in ((left, 0.0625), (right, -0.0625)):
        centered = rows - rows.mean(0)
        assert (centered[:, 60] @ centered[:, 90]) / len(rows) == expected
    assert np.sum(left[:, 60] * left[:, 90]) == 0.5 and np.sum(right[:, 60] * right[:, 90]) == 0.0


def test_nominal_overflow_intact_and_conserved_charge():
    x = sample([(60.0, 60.49, 60.5, 299.45, 299.5, 300.0, 1023.49, 1023.5), (60.0, 300.0)])
    x = replace(x, adduct_id=np.array([0, 2], np.int16))
    actual = dense(x)
    assert actual[0, 60] / actual[0, 61] == pytest.approx(np.sqrt(2))
    assert actual[0, 300] / actual[0, 61] == pytest.approx(0.2 * np.sqrt(2))
    assert actual[0, 1023] / actual[0, 61] == pytest.approx(0.2 * np.sqrt(2))
    assert actual[1, 60] == actual[1, 300] == actual[1, 1024 + 480]
    np.testing.assert_array_equal(issue.encode(x)[-1], [[1, 0], [0, 0]])


def test_charge_corrected_loss_tail_and_only_intact_row():
    x = sample([(60.0,), (300.0,)])
    x = replace(x, adduct_id=np.array([2, 0], np.int16), precursor_mz=np.array([600.0, 300.0]))
    a = dense(x)
    assert a[0, -1] == pytest.approx(2**-0.5)
    assert a[1, 300] == 1
    np.testing.assert_array_equal(issue.encode(x)[-1], [[0, 1], [0, 0]])


def test_random_untruncated_direct_reference():
    rng = np.random.default_rng(38118)
    sizes = [1, 3, 32, 144, 512]
    n = len(sizes)
    peaks = [np.sort(rng.uniform(11, 1100, m)) for m in sizes]
    power = rng.uniform(0.001, 200, sum(sizes))
    x = sample(peaks, power=power)
    z = np.array([1, 2, 1, 2, 1])
    x = replace(x, adduct_id=np.array([1, 2, 0, 2, 0]), precursor_mz=np.linspace(50, 1030, n))
    ref = []
    for s, charge in enumerate(z):
        lo, hi = x.peak_off[s : s + 2]
        mz = x.mz[lo:hi]
        intensity = x.intensity[lo:hi].astype(float)
        loss = (x.precursor_mz[s] - mz) * charge
        keep = loss > 0.55

        def hist(a, w):
            return np.bincount(np.minimum(1023, np.floor(a + 0.5).astype(int)), weights=w, minlength=1024)

        bins = np.r_[
            hist(mz, intensity * np.where((mz > x.precursor_mz[s] - 0.55) & (charge == 1), 0.04, 1.0)),
            hist(loss[keep], intensity[keep]),
        ]
        ref.append(np.sqrt(bins / bins.sum()))
    np.testing.assert_allclose(dense(x), ref, atol=1e-8, rtol=1e-7)
    assert np.count_nonzero(ref[-1]) > 512


def test_metadata_blind_and_scale_free():
    x = sample([(37.0, 99.0, 120.0), (74.0, 80.0)])
    y = replace(
        x,
        ce=np.ones_like(x.ce),
        lib_id=x.lib_id + 1,
        domain_id=x.domain_id + 2,
        high_res=~x.high_res,
        scan=x.scan + 10,
        mol_id=x.mol_id + 5,
        intensity=x.intensity * np.array([2, 2, 2, 8, 8], np.float32),
    )
    np.testing.assert_array_equal(dense(x), dense(y))


@pytest.mark.parametrize("bad", ("adduct_id", "mz", "intensity", "owner_offsets", "peak_off"))
def test_invalid_measurement(bad):
    x = sample([(10.0, 30.0), (20.0, 40.0)])
    v = getattr(x, bad).copy()
    v[0] = -1
    with pytest.raises(ValueError, match="geometry"):
        issue.encode(replace(x, **{bad: v}))


def test_invalid_scan_ordering():
    with pytest.raises(ValueError, match="unordered"):
        issue.encode(sample([(40.0, 30.0)]))


def roster():
    x = sample([(60.0, 90.0), (60.0, 90.0), (70.0, 80.0), (45.0,), (46.0,)], owners=(1, 1, 2, 3, 3))
    # Physical scan order crosses both roles and owners.
    x = replace(x, scan=np.array([0, 4, 2, 1, 3], np.uint32))
    rows = np.column_stack((x.scan, x.mol_id))[np.argsort(x.scan)]
    return x, dict(fit=rows[rows[:, 1] != 2], receiver=rows[rows[:, 1] == 2])


def test_exact_scan_placement_and_isolated_receipts(tmp_path, monkeypatch):
    x, groups = roster()
    proof = issue.build(tmp_path, groups, [x])
    monkeypatch.setattr(m, "ROOT", tmp_path)
    for role, pairs in groups.items():
        monkeypatch.setattr(m, role.upper() + "_PAIRS", m._sha(pairs))
        monkeypatch.setattr(m, role.upper(), proof[role]["sha256"])
        data = m.load().for_fit(pairs)
        assert not data.values.flags.writeable and not hasattr(data, "scan")
        expected = dense(x)[np.isin(x.mol_id, data.owners)]
        values = np.zeros_like(expected)
        values[np.repeat(np.arange(len(values)), np.diff(data.indptr)), data.indices] = data.values
        np.testing.assert_array_equal(expected, values)
        assert issue.summarize(data)["flat_multi"] == int(role == "fit")
        assert data.owner_offsets[-1] == len(pairs)
    path = tmp_path / "receiver" / "values"
    path.chmod(0o600)
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="hash"):
        m.load().for_fit(groups["receiver"])
    assert len(m.load().for_fit(groups["fit"])) == 2
    for wrong in (groups["fit"][::-1], groups["fit"][:2], groups["fit"].astype(float)):
        with pytest.raises(ValueError):
            m.load().for_fit(wrong)


def test_changed_scan_or_mixed_role_rejected(tmp_path):
    x, groups = roster()
    with pytest.raises(ValueError, match="substitution"):
        issue.build(tmp_path, groups, [replace(x, scan=x.scan + 1)])


def test_cross_role_overlap_fails(tmp_path):
    x, groups = roster()
    with pytest.raises(ValueError, match="overlapping"):
        issue.build(tmp_path, dict(fit=groups["fit"], receiver=groups["fit"]), [x])


def test_invalid_csr_bounds_and_norm():
    rows = np.array([[1, 1], [2, 1]], np.uint32)
    data = m.Rows(np.array([1]), np.array([0, 2]), np.array([0, 1, 2]), np.array([0, 1]), np.ones(2), "")
    m._validate(data, rows)
    for bad in (
        replace(data, owner_offsets=np.array([0, 1])),
        replace(data, indptr=np.array([0, 0, 2])),
        replace(data, indices=np.array([0, m.WIDTH])),
        replace(data, values=np.array([1.0, -1.0])),
        replace(data, values=np.array([1.0, 0.5])),
    ):
        with pytest.raises(ValueError):
            m._validate(bad, rows)
