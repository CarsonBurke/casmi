from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import rel_ions as ions
from scripts.discovery import rel_ions_issue as issue
from scripts.discovery.panel_spectra import TrainingBatch


def batch(counts=(2, 2, 1), owners=(7, 7, 9)):
    n = len(owners)
    ce = np.full((n, 6), np.nan, "f4")
    ce[:, 0] = np.arange(n) * 20 + 20
    if n > 2:
        ce[2, :] = np.nan
        ce[1, 1] = 35
    size = sum(counts)
    mol = np.asarray(owners, "u4")
    return TrainingBatch(
        scan=np.arange(n, dtype="u4"),
        mol_id=mol,
        owner_offsets=np.r_[0, np.flatnonzero(np.diff(mol)) + 1, n],
        precursor_mz=np.full(n, 221.0000001),
        adduct_id=np.zeros(n, dtype="i2"),
        lib_id=np.ones(n, dtype="i1"),
        domain_id=np.ones(n, dtype="i1"),
        high_res=np.ones(n, bool),
        ce=ce,
        peak_off=np.r_[0, np.cumsum(counts)],
        mz=np.arange(size, dtype="f8") + 100.00000008,
        intensity=np.arange(size, dtype="f4") + 1,
        _vocab=("[M+H]+", "[M+Na]+", "[M+K]+"),
    )


@pytest.mark.slow(reason="First compilation of streaming ion choice")
def test_scan_groups_and_mass_precision():
    b = batch()
    b.mz[-1] = 221.0000008
    x = ions.encode(b)
    assert x.valid.sum(1).tolist() == [4, 1]
    assert x.values.shape == (2, 96, 16) and x.values.dtype == np.float32
    assert not np.any(x.values[~x.valid])
    first = x.values[0, 0]
    np.testing.assert_allclose(first[3:], [2 / 3, 2, 0, 6, 1, 1, 2, 20, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(x.values[0, 1, 8:], [2, 2, 40, 35, 0, 0, 0, 0])
    assert x.values[1, 0, 8] == 0 and x.values[1, 0, 5] == 0
    assert x.values[1, 0, 1] == np.float32(b.precursor_mz[-1] - b.mz[-1]) < 0
    assert x.values[1, 0, 0] == x.values[1, 0, 2]
    arbitrary = replace(
        b, scan=b.scan + 5000, mol_id=b.mol_id + 200, lib_id=b.lib_id + 7, domain_id=b.domain_id + 3
    )
    assert ions.encode(arbitrary).sha256 == x.sha256
    swapped = replace(b, ce=b.ce[[1, 0, 2]])
    z = ions.encode(swapped)
    assert z.sha256 != x.sha256
    assert np.array_equal(x.values[:, :, :8], z.values[:, :, :8])


def test_joint_loss_pairing_witness():
    from casmi.chem import parse_adduct

    b = batch((1, 1, 1), (4, 4, 4))
    p = np.array([parse_adduct(k).ion_mz(300.0) for k in b._vocab])
    x = 100.015 + np.array([0.0, p[2] - p[0], p[2] - p[1]])
    a = replace(
        b,
        precursor_mz=p,
        adduct_id=np.arange(3, dtype="i2"),
        mz=x,
        intensity=np.ones(3, "f4"),
        ce=np.ones((3, 6), "f4") * 20,
    )
    changed = replace(a, mz=np.roll(a.mz, 1))
    left, right = ions.encode(a), ions.encode(changed)
    np.testing.assert_array_equal(left.values[0, :, 0], right.values[0, :, 0])
    np.testing.assert_array_equal(np.sort(left.values[0, :, 1]), np.sort(right.values[0, :, 1]))
    assert not np.array_equal(left.values[0, :, 1], right.values[0, :, 1])


def test_fraction_optimality_under_scan_coverage():
    b = batch((100, 2000), (1, 1))
    b.intensity[:] = 1
    # All peaks in the second scan have lower fractional intensity.
    # Its strongest peak must survive while less intense peaks stay outside.
    x = ions.encode(b)
    assert x.valid.all()
    assert np.bincount(x.values[0, :, 5].astype(int)).tolist() == [95, 1]
    np.testing.assert_allclose(x.values[0, :, 3].sum(dtype=np.float64), 0.95 + 1 / 2000)
    np.testing.assert_array_equal(np.sort(x.values[0, :, 0]), np.r_[b.mz[:95], b.mz[100]].astype("f4"))
    many = batch((1,) * 130, (1,) * 130)
    y = ions.encode(many)
    assert len(np.unique(y.values[0, :, 5])) == 96
    assert (y.values[0, :, 9] == 130).all()


def test_reject_invalid_scan_boundaries_or_observations():
    b = batch()
    for altered in (
        replace(b, owner_offsets=np.array([0, 1, 3])),
        replace(b, peak_off=np.array([0, 2, 2, 5])),
        replace(b, mz=np.full_like(b.mz, np.nan)),
        replace(b, intensity=-b.intensity),
        replace(b, ce=b.ce[:, :5]),
        replace(b, adduct_id=b.adduct_id - 1),
    ):
        with pytest.raises(ValueError):
            ions.encode(altered)


def split(monkeypatch, b):
    pairs = np.column_stack((b.scan, b.mol_id))
    groups = dict(fit=pairs[:2], receiver=pairs[2:])
    monkeypatch.setattr(ions, "EXPOSURE", {k: issue._sha(v) for k, v in groups.items()})
    return groups


def test_role_isolation_immutable_reads_and_changed_input(tmp_path, monkeypatch):
    b = batch()
    groups = split(monkeypatch, b)
    monkeypatch.setattr(ions, "ROOT", tmp_path)
    report = issue.build(tmp_path, groups, [b])
    for role in groups:
        monkeypatch.setattr(ions, role.upper(), report[role]["sha256"])
    a, c = ions.load_fit(), ions.load_receiver()
    assert a.owners.tolist() == [7] and c.owners.tolist() == [9]
    assert np.array_equal(np.concatenate((a.values, c.values)), ions.encode(b).values)
    for column in (a.owners, a.values, a.valid):
        with pytest.raises(ValueError):
            column.setflags(write=True)
    with pytest.raises(ValueError, match="role"):
        ions._open(tmp_path / "fit", a.sha256, "receiver")
    with pytest.raises(ValueError, match="existing"):
        issue.issue()
    path = tmp_path / "receiver" / "values"
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="payload"):
        ions.load_receiver()
    assert ions.load_fit().sha256 == a.sha256


def test_reject_substituted_physical_scans(tmp_path, monkeypatch):
    b = batch()
    groups = split(monkeypatch, b)
    with pytest.raises(ValueError, match="physical"):
        issue.build(tmp_path, groups, [replace(b, scan=b.scan + 1)])
