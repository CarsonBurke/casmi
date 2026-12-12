"""Measurement round trips preserve empty owners, multi-energy scans and minor ions."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import atom_measurement_issue as issue
from scripts.discovery import atom_measurement_store as store


@pytest.fixture()
def package(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    folder = tmp_path / "history"
    folder.mkdir()
    vocab = ("[M+H]+", "[M-H]-")
    monkeypatch.setattr(
        issue.panel_spectra, "ADDUCTS_SHA", hashlib.sha256("\n".join(vocab).encode()).hexdigest()
    )

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.precursor_mz)

    ce = np.full((2, 6), np.nan, np.float32)
    ce[0, :2] = [20, 40]
    b = Batch(
        _vocab=vocab,
        ce=ce,
        precursor_mz=np.array([202.011, 311.1]),
        owner_offsets=np.array([0, 1, 2]),
        peak_off=np.array([0, 2, 3]),
        mz=np.array([127.123456789, 209.0, 230.0]),
        intensity=np.array([1e-12, 1, 1], np.float32),
        adduct_id=np.array([0, 1]),
    )
    owners = np.array(["aa", "bb", "cc"])
    record = issue.write(
        folder, "history", owners, [(slice(0, np.int64(3)), b, np.array([8, 1]), np.array([1, 0, 1]))], {}
    )
    receipt = folder / "receipt.json"
    receipt.write_text(json.dumps(record))
    receipt.chmod(0o400)
    return folder, store.digest(receipt)


def test_archive_and_device(package):
    _, pin = package
    x = store.load("history", pin)
    assert x.owner_offsets.tolist() == [0, 1, 1, 2]
    assert x.scan.tolist() == [8, 1]
    assert x.mz.tolist() == [127.123456789, 209.0, 230.0]
    assert x.charge.tolist() == [1, -1]
    assert not x.mz.flags.writeable
    y = x.device("cpu")
    assert y.mz.dtype == torch.float32 and y.intensity[0] > 0
    assert y.ce[0, :2].tolist() == [20, 40] and y.ce[1].isnan().all()
    assert x.device("cpu", mass_dtype=torch.float64).mz.tolist() == x.mz.tolist()
    with pytest.raises(ValueError, match="boundaries"):
        store.validate(replace(x, peak_off=np.array([0, 0, 3], np.int32)))
    with pytest.raises(ValueError, match="precision"):
        x.device("cpu", mass_dtype=torch.float16)


def test_wrong_exposure_and_tamper(package):
    folder, pin = package
    with pytest.raises(ValueError, match="wrong measurement pin"):
        store.load("history", "0" * 64)
    path = folder / "ce"
    path.chmod(0o600)
    path.write_bytes(bytes(path.stat().st_size))
    path.chmod(0o400)
    with pytest.raises(ValueError, match="changed measurement column"):
        store.load("history", pin)
    folder.rename(folder.with_name("fit"))
    with pytest.raises(ValueError, match="changed measurement role"):
        store.load("fit", pin)
