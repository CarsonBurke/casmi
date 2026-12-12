"""Verify a pair of small synthetic stores with sentinel measurements outside fit."""

import hashlib
import pickle

import numpy as np
import polars as pl
import pytest

from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_spectra as s
from scripts.discovery import panel_spectra_issue as issue


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(root):
    root.mkdir()
    (root / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame(
        dict(
            mol_id=[2, 2, 7, 4, 2],
            spec_id=[4, 3, 0, 2, 1],
            adduct=["[M+H]+"] * 5,
            adduct_id=[0] * 5,
            n_peaks=[2] * 5,
            lib_id=[1] * 5,
            domain_id=[0] * 5,
            high_res=[True] * 5,
            precursor_mz=[100.0, 200.0, 300.0, 400.0, 500.0],
        ),
        schema_overrides={"mol_id": pl.UInt32},
    ).write_parquet(root / "meta.parquet")
    np.save(root / "mz.npy", np.arange(10, dtype="<f8"))
    np.save(root / "intensity.npy", np.arange(10, dtype="<f4") + 0.5)
    np.save(root / "ce.npy", np.arange(30, dtype="<f4").reshape(5, 6))
    np.save(root / "peak_off.npy", np.arange(0, 11, 2, dtype="<i8"))


@pytest.fixture
def stores(tmp_path, monkeypatch):
    for name in ("CORPUS", "LIBRARY"):
        root = tmp_path / name
        monkeypatch.setattr(s, name, root)
        write(root)
    monkeypatch.setattr(s, "STRUCTURES", tmp_path / "inventory")
    s.STRUCTURES.write_bytes(b"frozen")
    monkeypatch.setattr(s, "RELEASE", tmp_path / "receipt" / "release.json")
    monkeypatch.setattr(s, "ADDUCTS_SHA", sha(s.CORPUS / "adducts.txt"))
    monkeypatch.setattr(s, "LIBRARY_META", sha(s.LIBRARY / "meta.parquet"))
    monkeypatch.setattr(s, "OWNERS_PER_BLOCK", 1)
    monkeypatch.setattr(allowed, "METADATA_SHA", sha(s.CORPUS / "meta.parquet"))
    monkeypatch.setattr(allowed, "STRUCTURES_SHA", sha(s.STRUCTURES))
    monkeypatch.setattr(allowed, "ROOT", tmp_path / "pairs")
    monkeypatch.setattr(allowed, "SCANS", 3)
    monkeypatch.setattr(allowed, "OWNERS", 2)
    allowed.ROOT.mkdir()
    rows = allowed.ROOT / allowed.PAIRS
    rows.write_bytes(np.asarray([[1, 2], [3, 4], [4, 2]], dtype="<u4").tobytes())
    monkeypatch.setattr(allowed, "PAIRS_SHA", sha(rows))
    (allowed.ROOT / allowed.RECEIPT).write_bytes(allowed._receipt())
    spans = s._Projection(s.CORPUS, allowed.Allowlist(), s.observed_sources()).coordinates
    monkeypatch.setattr(issue, "SPANS_SHA", spans)
    raw = issue.proof()
    monkeypatch.setattr(s, "RECEIPT_SHA", hashlib.sha256(raw).hexdigest())
    issue.publish(raw)


def test_owner_bags_and_raw_arrays_use_only_approved_physical_rows(stores):
    data = s.TrainingSpectra()
    assert len(data) == 2
    first, second = data
    assert first.scan.tolist() == [1, 4] and second.scan.tolist() == [3]
    assert first.owners.tolist() == [2] and second.owners.tolist() == [4]
    assert first.owner_offsets.tolist() == [0, 2]
    assert first.mz.tolist() == [2, 3, 8, 9]
    assert first.intensity.tolist() == [2.5, 3.5, 8.5, 9.5]
    assert first.ce[:, 0].tolist() == [6, 24]
    assert first.precursor_mz.tolist() == [200, 500]
    assert first.peak_off.tolist() == [0, 2, 4]
    with pytest.raises(ValueError):
        first.scan.flags.writeable = True
    assert data[np.int32(0)].digest() == first.digest()
    for bad in (True, -1, len(data), 0.0):
        with pytest.raises(IndexError):
            data[bad]


def test_worker_transfer_reopens_without_serializing_source_arrays(stores):
    data = s.TrainingSpectra()
    with pytest.raises(TypeError):
        pickle.dumps(data._projection)
    payload = pickle.dumps(data)
    assert len(payload) < 128
    s.RELEASE.write_text("{}")
    with pytest.raises(ValueError, match="measurement receipt"):
        pickle.loads(payload)


@pytest.mark.parametrize("field", ["intensity", "mz", "ce"])
def test_measurement_modified_after_open_is_rejected(stores, field):
    data = s.TrainingSpectra()
    arr = np.load(s.CORPUS / (field + ".npy"), mmap_mode="r+")
    arr[1 if field == "ce" else 2] += 1
    arr.flush()
    with pytest.raises(ValueError, match="acquisition content"):
        data[0]
    with pytest.raises(ValueError, match="measurement mismatch"):
        issue.proof()


def test_disallowed_measurements_never_enter_blocks(stores):
    arr = np.load(s.CORPUS / "mz.npy", mmap_mode="r+")
    arr[[0, 1, 4, 5]] = np.nan
    arr.flush()
    assert issue.proof() == s.RELEASE.read_bytes()
    assert all(np.isfinite(batch.mz).all() for batch in s.TrainingSpectra())


def test_equal_length_offset_reassignment_rejected_before_gather(stores):
    np.save(s.CORPUS / "peak_off.npy", np.array([0, 0, 2, 6, 8, 10], dtype="<i8"))
    with pytest.raises(ValueError, match="approved spans"):
        s.TrainingSpectra()
    with pytest.raises(ValueError, match="peak coordinates"):
        issue.proof()


def test_pair_binding_rejects_reassigned_owner_even_with_rebound_metadata(stores, monkeypatch):
    path = s.CORPUS / "meta.parquet"
    table = pl.read_parquet(path)
    table[1, "mol_id"] = 4
    table.write_parquet(path)
    monkeypatch.setattr(allowed, "METADATA_SHA", sha(path))
    (allowed.ROOT / allowed.RECEIPT).write_bytes(allowed._receipt())
    with pytest.raises(ValueError, match="unauthorized scan or owner"):
        s.TrainingSpectra()


@pytest.mark.parametrize("name", ["inventory", "vocab", "metadata", "pairs", "receipt"])
def test_reject_source_substitution(stores, name):
    paths = {
        "inventory": s.STRUCTURES,
        "vocab": s.CORPUS / "adducts.txt",
        "metadata": s.CORPUS / "meta.parquet",
        "pairs": allowed.ROOT / allowed.PAIRS,
        "receipt": s.RELEASE,
    }
    paths[name].write_bytes(b"changed")
    with pytest.raises(ValueError):
        s.TrainingSpectra()


def test_another_authentic_block_is_rejected_at_wrong_position(stores, monkeypatch):
    data = s.TrainingSpectra()
    other = data[1]
    monkeypatch.setattr(data._projection, "block", lambda index: other)
    with pytest.raises(ValueError, match="acquisition content"):
        data[0]


def test_digest_binds_complete_owner_and_scan_axes(stores):
    from dataclasses import replace

    first = s.TrainingSpectra()[0]
    for fields in (
        dict(owner_offsets=np.array([0, 1, 2])),
        dict(scan=first.scan[::-1]),
        dict(peak_off=np.array([0, 3, 4])),
        dict(mz=first.mz.astype(np.float32)),
    ):
        assert replace(first, **fields).digest() != first.digest()
