"""Provenance, physical integrity and censoring precede any contact with existing spectra."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from scripts.discovery import botanical_release as r
from scripts.discovery import botanical_sources as s


@pytest.fixture
def sample():
    meta = {
        "LICENSE": "CC BY",
        "FEATURE_ID": "MSBNK-BOKU_iBAM-a1",
        "AUTHORS": "Test, BOKU University",
        "COMMENT": "CONFIDENCE standard compound;A",
        "MSLEVEL": "2",
        "MS_MS_TYPE": "MS2",
        "MS_IONIZATION": "ESI",
        "INSTRUMENT": "Orbitrap IQ-X (fake)",
        "FRAGMENTATION_METHOD": "CID",
        "FOCUS_ION_TYPE": "[M+H]+",
        "ADDUCT": "[M+H]+",
        "CHARGE": "0-",
        "IONMODE": "+",
        "PKNUM": "3",
        "SMILES": "CO",
        "INCHIKEY": "AAAAAAAAAAAAAA-TEST",
        "INCHI": "unassigned",
        "FORMULA": "CH4O",
        "PEPMASS": "33.03349",
        "COLLISION_ENERGY": "30 eV",
    }
    return [
        "BEGIN IONS",
        *[f"{k}: {v}" for k, v in meta.items()],
        "10.0003 2",
        "12.0009 1",
        "19.0001 7",
        "END IONS",
    ]


def test_malformed_ions_and_mixed_rights_fail_closed(sample):
    assert next(s.mgf(sample)).accession.endswith("a1")
    for lines in [
        sample[:-1],
        ["BEGIN IONS", "LICENSE: CC BY", *sample[1:]],
        sample[:1] + ["LICENSE: other"] + sample[2:],
        [*sample[:-2], "END IONS"],
    ]:
        with pytest.raises(ValueError):
            list(s.mgf(lines))


def test_mass_power_and_ion_mode(sample):
    scan = next(s.mgf(sample))
    assert r.measure(scan) == ""
    identity = (scan.key, "CH4O", 32.02621475)
    assert r.support(scan, identity) == ""
    assert r.support(replace(scan, pmz=34), identity) == "mass"
    assert r.support(replace(scan, mode="-"), identity) == "unsupported"
    assert r.support(replace(scan, adduct="[2M+H]+"), identity) == "unsupported"
    assert r.support(replace(scan, formula="CH2O"), identity) == "formula"
    assert r.support(replace(scan, key="X" * 14), identity) == "unverified_key"
    assert r.measure(replace(scan, mz=np.zeros(3))) == "malformed_peak"
    assert r.measure(replace(scan, mz=np.array([1, 2, np.nan]))) == "nonfinite"
    assert r.measure(replace(scan, power=np.array([1, 0, 1]), mz=np.array([1.111, 0, 2.003]))) == ""


def test_denial_closes_through_unevaluated_alias():
    groups = r.groups.closure(4, [r.linked([{"a", "b"}, {"b", "c"}, {"c", "d"}, {"e"}])])
    assert r.groups.touches(groups, np.array([False, False, True, False])).tolist() == [
        True,
        True,
        True,
        False,
    ]


def test_pending_retains_sibling_and_disallows_training(tmp_path, sample):
    a = next(s.mgf(sample))
    b = replace(a, accession="new", power=np.array([0.0, 1.0, 4.0]))
    receipt = r.pending([a, b], a.source, {a.smiles: a.key}, tmp_path)
    assert (
        not receipt["allow_training"] and not receipt["allow_evaluation"] and not receipt["allow_promotion"]
    )
    table = pl.read_parquet(tmp_path / a.source / "spectra.parquet")
    assert table["mol_id"].to_list() == [0, 0]
    assert table["scan_id"].to_list() == [0, 1]
    assert table["mz"][1].to_list() == a.mz[1:].tolist()


def test_both_sources_reject_unissued_path(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    for d in (s.RY, s.LI):
        bad = replace(d, size=1)
        (tmp_path / bad.path).write_bytes(b"x")
        with pytest.raises(ValueError, match="digest"):
            bad.verify()
