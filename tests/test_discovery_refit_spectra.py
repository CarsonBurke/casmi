"""Synthetic measured inputs and local release fixtures only."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import refit_spectra as r
from scripts.discovery import refit_spectra_features as features
from scripts.discovery import refit_spectra_issue as issue
from scripts.discovery.panel_spectra import TrainingBatch


def batch(owners=(4, 7, 4), peaks=(72.0, 73.003355, 73.99705, 100.0, 170.0)):
    owner = np.asarray(owners, np.uint32)
    scan = np.arange(len(owner), dtype=np.uint32)
    order = np.lexsort((scan, owner))
    offsets = np.r_[0, np.cumsum(np.unique(owner, return_counts=True)[1])]
    n = len(owner)
    count = len(peaks)
    sample = TrainingBatch(
        scan=scan[order],
        mol_id=owner[order],
        precursor_mz=np.full(n, 170.0),
        adduct_id=np.zeros(n, np.int16),
        lib_id=np.zeros(n, np.int8),
        domain_id=np.zeros(n, np.int8),
        high_res=np.ones(n, bool),
        owner_offsets=offsets,
        ce=np.full((n, 6), np.nan, np.float32),
        peak_off=np.arange(n + 1, dtype=np.int64) * count,
        mz=np.tile(np.asarray(peaks, np.float64), n),
        intensity=np.ones(n * count, np.float32),
        _vocab=("[M+H]+", "[M-H]-"),
    )
    for values in vars(sample).values():
        if isinstance(values, np.ndarray):
            values.flags.writeable = False
    return sample


def frozen(x):
    x.flags.writeable = False
    return x


def test_multiscale_sparse_features_ignore_identifiers_and_raw_intensity_scale():
    x = batch()
    ptr, idx, val = features.encode(x)
    r._validate_csr(ptr, idx, val, 2)
    a, b = slice(ptr[0], ptr[1]), slice(ptr[1], ptr[2])
    np.testing.assert_array_equal(idx[a], idx[b])
    np.testing.assert_allclose(val[a], val[b], rtol=1e-6)
    assert features.BASE[5] + 72 in idx and features.BASE[5] + 1024 + 72 in idx
    assert 72 * 50 in idx and (features.BASE[1] + 98 * 50) in idx
    y = replace(
        x,
        scan=x.scan + 300,
        mol_id=x.mol_id + 100,
        lib_id=x.lib_id + 3,
        domain_id=x.domain_id + 1,
        intensity=frozen(x.intensity * 16),
    )
    for left, right in zip((ptr, idx, val), features.encode(y), strict=True):
        np.testing.assert_array_equal(left, right)


def test_energy_and_negative_ion_mode_change_context_and_polarity():
    x = batch((6,))
    ce = frozen(np.full_like(x.ce, 35))
    neg = frozen(np.ones_like(x.adduct_id))
    old = features.encode(x)[1]
    new = features.encode(replace(x, ce=ce, adduct_id=neg))[1]
    assert not np.array_equal(old, new)
    assert features.BASE[6] + 896 + 72 in old and features.BASE[6] + 72 in new
    assert features.BASE[7] + 32 in old and features.BASE[7] + 32 + 8 in new
    assert np.array_equal(old[old < features.BASE[4]], new[new < features.BASE[4]])


def test_top_budget_tie_break_and_normalization():
    sample = batch((4,), np.linspace(10, 130, 500))
    ptr, idx, w = features.encode(sample)
    r._validate_csr(ptr, idx, w, 1)
    counts = np.histogram(idx, bins=features.BASE)[0]
    assert counts[0] == counts[1] == 128 and np.all(counts <= features.BUDGET)
    assert np.array_equal(idx[:128], (sample.mz[:128] * 50 + 0.5).astype(np.int32))
    assert len(w) <= r.MAX_TOKENS and np.linalg.norm(w) == pytest.approx(1)


def test_bad_ranges_checked_before_compiled_access():
    x = batch()
    for y in (
        replace(x, adduct_id=np.full(3, -1)),
        replace(x, peak_off=np.array([0, 0, 10, 15])),
        replace(x, owner_offsets=np.array([0, 3, 4])),
    ):
        with pytest.raises(ValueError):
            features.encode(y)


@pytest.fixture
def release(tmp_path, monkeypatch):
    x = batch()
    expected = np.array([[0, 4], [1, 7], [2, 4]], np.uint32)

    class Access:
        pairs = expected

    monkeypatch.setattr(r.allowed, "Allowlist", Access)
    monkeypatch.setattr(r.allowed, "SCANS", 3)
    monkeypatch.setattr(r.allowed, "OWNERS", 2)
    monkeypatch.setattr(r.physical, "TrainingSpectra", lambda: (x,))
    monkeypatch.setattr(r, "RELEASE", tmp_path / "measured" / "receipt.json")
    r.RELEASE.parent.mkdir()
    digest = issue.build(r.RELEASE.parent)
    monkeypatch.setattr(r, "RECEIPT_SHA", digest)
    return r.load()


def test_whole_owner_projection_and_immutable_headers(release):
    x = release
    assert x.width == 65536 and x.sha256 == r.RECEIPT_SHA
    assert x.owners.tolist() == [4, 7] and x.scan.tolist() == [0, 2, 1]
    y = x.for_fit(np.array([[0, 4], [2, 4]], dtype=np.uint32))
    assert y.scan.tolist() == [0, 2] and y.owner_offsets.tolist() == [0, 2]
    assert np.array_equal(y.values, x.values[: x.indptr[1]])
    assert np.array_equal(y.indices, x.indices[: x.indptr[1]])
    with pytest.raises(ValueError):
        y.values.flags.writeable = True
    header = y.indices
    assert y.indices is not header and y.indices.base is header.base
    assert y.indices.dtype == np.int32


@pytest.mark.parametrize(
    "rows",
    [
        [[0, 4]],
        [[0, 4], [2, 7]],
        [[0, 4], [3, 4]],
        [[0, 4], [0, 4]],
        [[2, 4], [0, 4]],
        [[1, 8]],
        [[0, 4], [1, 4], [2, 7]],
        [[0.0, 4.0], [2.0, 4.0]],
        [[-1, 4], [2, 4]],
        [[2**32, 4], [2**32 + 2, 4]],
    ],
)
def test_reject_incomplete_substituted_or_invalid_role(release, rows):
    with pytest.raises(ValueError):
        release.for_fit(np.asarray(rows))


@pytest.mark.parametrize("column", list(r.TYPES))
def test_changed_array_rejected_even_with_replaced_local_receipt(release, column):
    path = r.RELEASE.parent / column
    data = path.read_bytes()[::-1]
    path.write_bytes(data)
    with pytest.raises(ValueError, match="changed sparse data"):
        r.load()
    spec = json.loads(r.RELEASE.read_bytes())
    spec["files"][column]["sha256"] = hashlib.sha256(data).hexdigest()
    r.RELEASE.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="receipt"):
        r.load()


@pytest.mark.parametrize(
    "idx,values",
    [
        ([1, 1], [0.8, 0.6]),
        ([1, 2], [0.8, 0.8]),
        ([1, 2], [0.8, -0.6]),
        ([1, 65536], [0.8, 0.6]),
        ([1, 2], [0.8, np.nan]),
        ([2, 1], [0.8, 0.6]),
    ],
)
def test_duplicate_unsorted_out_of_range_and_bad_weight(idx, values):
    with pytest.raises(ValueError):
        r._validate_csr(np.array([0, 2]), np.array(idx), np.array(values), 1)
