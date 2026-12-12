"""Synthetic physics fixtures and authenticated role-axis checks."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import continuous_spectra as smooth
from scripts.discovery import continuous_spectra_issue as issue
from scripts.discovery import panel_spectra, refit_spectra
from scripts.discovery import refit_spectra_features as hard


def fixture(peaks=(99.0892, 99.0904, 499.98, 500.05), pmz=650.0):
    mz = np.asarray(peaks, np.float64)
    b = panel_spectra.TrainingBatch(
        scan=np.array([0, 2, 1], np.uint32),
        mol_id=np.array([1, 1, 2], np.uint32),
        precursor_mz=np.full(3, pmz),
        adduct_id=np.zeros(3, np.int16),
        lib_id=np.zeros(3, np.int8),
        domain_id=np.zeros(3, np.int8),
        high_res=np.ones(3, bool),
        owner_offsets=np.array([0, 2, 3], np.int64),
        ce=np.full((3, 6), np.nan, np.float32),
        peak_off=np.arange(4, dtype=np.int64) * len(mz),
        mz=np.tile(mz, 3),
        intensity=np.ones(3 * len(mz), np.float32),
        _vocab=("[M+H]+",),
    )
    for v in vars(b).values():
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
    p, i, v = hard.encode(b)
    old = refit_spectra.Spectra(
        *(t.tobytes() for t in (b.owners, b.owner_offsets, b.scan, p, i, v)), "unused"
    )
    return b, old


@pytest.mark.parametrize("a,b,width", [(500, 1200, 32768), (250, 600, 16384)])
def test_grid_weights(a, b, width):
    f = issue._position
    assert f(a - 0.01, a, b, width) == pytest.approx(a * 50 - 0.5)
    assert f(a, a, b, width) == a * 50
    assert f(a + 0.05, a, b, width) == pytest.approx(a * 50 + 0.5)
    assert f(b - 0.05, a, b, width) == pytest.approx(a * 50 + (b - a) * 10 - 0.5)
    assert f(b + 0.5, a, b, width) == pytest.approx(a * 50 + (b - a) * 10 + 0.5)
    assert f(5000.0, a, b, width) == width - 1


def test_9909_boundary_and_loss_orientation():
    fields = []
    for mass in [99.0892, 99.0904]:
        b, old = fixture((mass,), 170.0)
        p, i, v, _, _ = issue.encode(b, old, 0)
        dense = np.zeros(hard.WIDTH)
        dense[i[: p[1]]] = v[: p[1]]
        f = dense[4954:4956]
        loss = dense[32768 + 3545 : 32768 + 3547]
        np.testing.assert_allclose(f / f.sum(), [(99.1 - mass) * 50, (mass - 99.08) * 50], atol=1.0e-6)
        np.testing.assert_allclose(loss / loss.sum(), f[::-1] / f.sum(), atol=1.0e-6)
        fields.append(f / np.linalg.norm(f))
    assert fields[0] @ fields[1] > 0.99


@pytest.mark.parametrize(
    "peaks", [(32.0, 77.0, 173.0), (649.95,), (500.0, 1200.0, 2100.0), np.arange(1.0, 505.0, 1.0)]
)
def test_shared_channels_and_unit_norm(peaks):
    b, old = fixture(peaks)
    p, i, v, count, power = issue.encode(b, old, 0)
    refit_spectra._validate_csr(p, i, v, len(old))
    assert (power > 0).all() and (power <= 1 + 1.0e-12).all()
    for a in range(len(old)):
        o = slice(*old.indptr[a : a + 2])
        n = slice(*p[a : a + 2])
        sel = i[n] >= issue.END
        prev = old.indices[o] >= issue.END
        np.testing.assert_array_equal(i[n][sel], old.indices[o][prev])
        np.testing.assert_array_equal(v[n][sel], old.values[o][prev])
        for j in range(2):
            lo, hi = hard.BASE[j : j + 2]
            before = old.values[o][(old.indices[o] >= lo) & (old.indices[o] < hi)]
            after = v[n][(i[n] >= lo) & (i[n] < hi)]
            assert len(after) == min(count[a, j], 128)
            assert np.linalg.norm(before) == pytest.approx(np.linalg.norm(after), abs=1.0e-6)
            if len(peaks) > 128:
                np.testing.assert_array_equal(
                    i[n][(i[n] >= lo) & (i[n] < hi)][:4],
                    old.indices[o][(old.indices[o] >= lo) & (old.indices[o] < hi)][:4],
                )


def test_immutable_separate_roles_and_pins(tmp_path):
    b, old = fixture()
    fit = np.array([[0, 1], [2, 1]], np.uint32)
    receiver = np.array([[1, 2]], np.uint32)
    specs = issue.build(tmp_path, {"fit": fit, "receiver": receiver}, [b], old)
    root = tmp_path / "fit"
    pin = specs["fit"]["sha256"]
    rows = smooth._sha(fit)
    x = smooth._open(root, pin, "fit", rows)
    np.testing.assert_array_equal(x.owners, [1])
    np.testing.assert_array_equal(x.scan, [0, 2])
    with pytest.raises(ValueError):
        x.values.flags.writeable = True
    with pytest.raises(ValueError):
        smooth._open(root, pin, "receiver", rows)
    with pytest.raises(ValueError):
        smooth._open(root, pin, "fit", smooth._sha(receiver))
    with pytest.raises(ValueError):
        smooth._validate(x, smooth._sha(receiver))
    (root / "scan").write_bytes(receiver.tobytes())
    with pytest.raises(ValueError):
        smooth._open(root, pin, "fit", rows)
    # The receiver release remains usable when the other role is unavailable.
    y = smooth._open(tmp_path / "receiver", specs["receiver"]["sha256"], "receiver", smooth._sha(receiver))
    np.testing.assert_array_equal(y.scan, [1])


def test_reject_swapped_physical_inputs():
    b, old = fixture()
    with pytest.raises(ValueError, match="scan binding"):
        issue.encode(replace(b, scan=b.scan[::-1]), old, 0)
    with pytest.raises(ValueError, match="invalid physical"):
        issue.encode(replace(b, intensity=-b.intensity), old, 0)


def test_retention_cannot_match_another_channel_or_owner():
    from scripts.discovery import continuous_verify

    op = np.array([0, 2, 4, 5])
    oi = np.array([0, 32769, 1, 32768, 50000])
    ov = np.array([0.5, 0.25, 0.125, 0.125, 0.5])
    nex = np.array([0, 2, 4, 5])
    indices = np.array([1, 32769, 0, 32769, 50000])
    result = continuous_verify._retention(op, oi, ov, nex, indices)
    np.testing.assert_array_equal(result[:, :, 2], [[1, 0], [1, 1], [0, 0]])
    np.testing.assert_array_equal(result[0, 0], [1, 0.25, 1, 0.25, 1])
    np.testing.assert_array_equal(result[1, :, 4], [1, 1])


def test_reference_check_allows_only_fine_redistribution():
    from scripts.discovery import continuous_verify

    b, old = fixture()
    p, i, v, *_ = issue.encode(b, old, 0)
    new = replace(old, _indptr=p.tobytes(), _indices=i.tobytes(), _values=v.tobytes())
    assert continuous_verify.compare(new, old)["unchanged"] > 0
    changed = v.copy()
    changed[-1] *= 1.05
    with pytest.raises(ValueError, match="nonfine"):
        continuous_verify.compare(replace(new, _values=changed.tobytes()), old)
    changed = v.copy()
    changed[0] *= 1.05
    with pytest.raises(ValueError, match="fine power"):
        continuous_verify.compare(replace(new, _values=changed.tobytes()), old)
