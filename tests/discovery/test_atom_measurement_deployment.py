"""Production-only physical spine tests, including hidden fine-target alignment faults."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from scripts.discovery import atom_measurement_deployment as reader
from scripts.discovery.atom_measurement_deployment_issue import check


def test_agreement_is_diagnostic():
    formula = np.zeros((2, len(chem.ELEMENTS)), np.int16)
    formula[:, chem.ELEMENT_INDEX["C"]] = 10
    formula[1, chem.ELEMENT_INDEX["N"]] = 1
    vocab = ("[M+H]+", "[M-H]-")
    neutral = formula @ chem.ELEMENT_MASSES
    direct = chem.parse_adduct(vocab[0]).ion_mz(neutral[0])
    sample = SimpleNamespace(
        ce=np.full((3, 6), np.nan),
        owner_offsets=np.array([0, 2, 3]),
        pmz=np.array([direct, direct + 1.003355, 1000.0]),
        charge=np.array([1, 1, -1]),
        adduct=np.array([0, 0, 1]),
    )
    report = check(sample, formula, vocab)
    assert report["full"]["owners"] == 2 and report["full"]["negative"] == 1
    assert report["full"]["any_match"] == 1 and report["full"]["all_match"] == 0
    assert report["n_free"]["matches"] == report["n_free"]["isotope"] == 1
    assert report["full"]["missing_ce"] == 3


def test_decoder_axis_and_fine_support(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "N", 2)
    monkeypatch.setattr(reader, "NNZ", 2)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(reader, "MENU", Path("."))
    directory = tmp_path / "observations"
    directory.mkdir()
    ids = np.arange(2, dtype=np.uint32) + reader.source.OFFSET
    hashes = {"owners": hashlib.sha256(ids).hexdigest()}

    def emit(field, x):
        (directory / field).write_bytes(x.tobytes())
        hashes[field] = hashlib.sha256(x).hexdigest()

    emit("indptr", np.array([0, 1, 2], np.int64))
    emit("values", np.ones(2, np.float32))
    emit("indices", np.array([123, 345], np.int32))
    x = reader.decoder(ids, hashes)
    assert x.indices.tolist() == [123, 345] and not x.indices.flags.writeable
    with pytest.raises(ValueError, match="wrong decoder owners"):
        reader.decoder(ids[::-1].copy(), hashes)
    emit("indices", np.array([123, 49152], np.int32))
    with pytest.raises(ValueError, match="empty fine target"):
        reader.decoder(ids, hashes)
