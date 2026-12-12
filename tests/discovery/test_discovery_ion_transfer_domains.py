"""The historical switch and source compatibility table apply only to explicit inputs."""

import hashlib
from dataclasses import fields

import numpy as np
import polars as pl
import pytest

from casmi.e2s.kpack import PackedSpectra
from scripts.discovery import ion_transfer_ancestry as ancestry
from scripts.discovery import ion_transfer_sources as sources


def test_observed_default_and_explicit_zero_replay(tmp_path, monkeypatch):
    vocab = tmp_path / "spectra_store" / "adducts.txt"
    vocab.parent.mkdir()
    vocab.write_text("[M+H]+\n")
    monkeypatch.setattr(ancestry, "LIB", tmp_path)
    monkeypatch.setattr(ancestry, "ADDUCT_SHA", hashlib.sha256(vocab.read_bytes()).hexdigest())
    raw = pl.DataFrame(
        dict(
            instrument_type=["qtof", "timstof", "orbitrap"],
            adduct=["[M+H]+"] * 3,
            precursor_mz=[100.0, 110.0, 200.0],
            collision_energy_ev=[[10.0, 20.0], None, [30.0]],
            ms2_mzs=[[50.0], [40.0, 90.0], [34.0]],
            ms2_normalized_intensities=[[1.0], [0.4, 0.6], [1.0]],
        )
    )
    legacy = PackedSpectra.build(ancestry.Physical(raw, legacy_zero_domain=True))
    native = PackedSpectra.build(ancestry.Physical(raw))
    np.testing.assert_array_equal(legacy.domain_id, [0, 0, 0])
    np.testing.assert_array_equal(native.domain_id, [1, 0, 2])
    assert not np.shares_memory(native.domain_id, native.lib_id)
    for f in fields(native):
        if f.name != "domain_id":
            np.testing.assert_equal(getattr(native, f.name), getattr(legacy, f.name))
    with pytest.raises(ValueError, match="missing measured instrument"):
        ancestry.Physical(raw.drop("instrument_type"))


def test_checked_revisions_are_scoped_and_pinned(tmp_path):
    assert len(sources.REVISIONS) == 2
    for (path, original), revision in sources.REVISIONS.items():
        assert sources.checked_source(path, original) == path
        assert sources.checked_source(path, revision) == path
        other = tmp_path / path.name
        other.write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match="protocol input changed"):
            sources.checked_source(other, original)
        with pytest.raises(ValueError, match="protocol input changed"):
            sources.checked_source(path, "0" * 64)
        assert sources.checked_source(other, revision) == other


@pytest.mark.parametrize("legacy", [False, True])
def test_transfer_emission_records_mode_and_preserves_existing_outputs(tmp_path, monkeypatch, legacy):
    import json

    from scripts.v33 import response_transfer_inputs as export

    calls = []

    class FakeSpectra:
        def save(self, target):
            target.mkdir()
            np.save(target / "domain_id.npy", np.array([0 if legacy else 2]))

    def project(*, legacy_zero_domain):
        calls.append(legacy_zero_domain)
        return FakeSpectra(), np.array([3]), np.array([[9, 10]]), np.array([0, 1]), {}, {}

    monkeypatch.setattr(export, "grant", lambda: 1)
    monkeypatch.setattr(export, "project", project)
    monkeypatch.setattr(export, "MolStore", lambda root: type("Store", (), {"root": root})())
    monkeypatch.setattr(export, "mol_cache", lambda: tmp_path / "store")
    monkeypatch.setattr(export, "project_features", lambda *args: {"x": np.zeros((1, 1))})
    out = tmp_path / "issued"
    options = {"legacy_zero_domain": True} if legacy else {}
    export.run(root=out, **options)
    assert calls == [legacy]
    receipt = json.loads((out / "receipt.json").read_bytes())
    assert receipt["instrument_mode"] == ("legacy-zero" if legacy else "measured")
    assert receipt["ancestry"] == export._sha(sources.ROOT / "ion_transfer_ancestry.py")
    with pytest.raises(ValueError, match="already published"):
        export.run(root=out, **options)
    assert calls == [legacy]
