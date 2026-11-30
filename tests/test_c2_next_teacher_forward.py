"""The c2-next Forward tape must preserve physical identity and ragged acquisition sums."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import N_PEAK_FEATURES
from scripts.c2_next import teacher_forward as teacher
from scripts.forward_v3.peak_features import PeakFeatureSidecar


def physical_fixture():
    off = np.array([0, 2, 5, 6], np.int64)
    spectra = PackedSpectra(
        mz=np.arange(6, dtype=np.float64), w=np.arange(6, dtype=np.float32), off=off, feat=None,
        adduct_id=np.array([0, 1, 2]), lib_id=np.array([1, 0, 2]), domain_id=np.array([4, 5, 6]),
        ce=np.array([[20, 40, np.nan], [12, np.nan, np.nan], [28, 66, 128]], np.float32),
        precursor_mz=np.array([400, 150, 512.18], np.float64), kept=np.full(3, True),
        charge=np.array([1, 1, -1]), carrier_mass=np.array([1.0, 22.0, 0.0]), carrier_h=np.array([1, 0, 0]),
    )
    features = np.arange(3 * N_PEAK_FEATURES, dtype=np.float32).reshape(-1, N_PEAK_FEATURES)
    return spectra, PeakFeatureSidecar(np.array([0, 2, 2, 3], np.int64), features, {})


def test_teacher_gathers_native_feature_offsets_and_original_scan_conditions():
    spectra, sidecar = physical_fixture()
    result = teacher.compact_native(spectra, sidecar, np.array([0, 2]))
    np.testing.assert_array_equal(result.mz, spectra.mz[[0, 1, 5]])
    np.testing.assert_array_equal(result.w, spectra.w[[0, 1, 5]])
    np.testing.assert_array_equal(result.off, [0, 2, 3])
    np.testing.assert_array_equal(result.feat, sidecar.features)
    np.testing.assert_array_equal(result.ce, spectra.ce[[0, 2]])
    np.testing.assert_array_equal(result.adduct_id, spectra.adduct_id[[0, 2]])
    np.testing.assert_array_equal(result.precursor_mz, spectra.precursor_mz[[0, 2]])
    with pytest.raises(ValueError, match="cover the exact measured scans"):
        teacher.compact_native(spectra, sidecar, np.array([0, 1]))


def test_teacher_sums_all_scans_by_exact_candidate_over_mixed_stores():
    cells = pl.DataFrame({"qid": [2, 2, 9], "metric_key": ["A" * 14, "B" * 14, "C" * 14],
                          "spectra": [[2, 0], [2, 0], [0]]})
    spectra, sidecar = physical_fixture()

    def score(store, spectra, annotations, rows, scans):
        assert annotations is None
        ll = store + rows + spectra.mz[spectra.off[scans]]
        return ll, {"tiles": 1, "split_tiles": 0}

    output, counters = teacher.score_cells(cells, [10, 40], np.array([1, 0, 0]), np.array([1, 2, 3]),
                                           spectra, sidecar, SimpleNamespace(score=score))
    assert output.select(*teacher.KEYS).equals(cells.select(*teacher.KEYS))
    assert output["score"].to_list() == [87., 29., 13.]
    assert counters == {"instances": 5, "unique_scans": 2, "tiles": 2, "split_tiles": 0}
    assert list(teacher.owner_blocks(cells, 1)) == [(0, 2), (2, 3)]


def test_teacher_checks_full_slate_digest_and_unique_candidate_identity(tmp_path):
    table = pl.DataFrame({"qid": [1, 1], "metric_key": ["B" * 14, "A" * 14],
                          "formula": ["CH4", "CH4"], "smiles": ["C", "[CH4]"]})
    path = tmp_path / "slate.parquet"
    table.write_parquet(path)
    stamp = receipt.file_digest(path)
    assert teacher.read_slate(path, stamp["sha256"])[0].equals(table.sort(teacher.KEYS))
    table.with_columns(metric_key=pl.lit("A" * 14)).write_parquet(path)
    with pytest.raises(ValueError, match="registered"):
        teacher.read_slate(path, stamp["sha256"])
    with pytest.raises(ValueError, match="one exact drawing"):
        teacher.read_slate(path, receipt.file_digest(path)["sha256"])


def test_teacher_admits_only_signed_truth_and_exact_offer_literals(tmp_path, monkeypatch):
    truth, rival = "A" * 14, "B" * 14
    slate = pl.DataFrame({"qid": [2, 2], "metric_key": [truth, rival], "formula": ["C2H6O", "C2H6O"],
                          "smiles": ["CCO", "COC"]})
    owners = pl.DataFrame({"qid": [2], "truth_key": [truth], "formula": ["C2H6O"]})
    members = pl.DataFrame({"mol_id": [2], "key": [truth], "formula": ["C2H6O"], "row": [7], "spectra": [[90, 91]]})
    provenance = {}
    for name, frame in (("owners.parquet", owners), ("negatives.parquet", slate.tail(1)),
                        ("smiles.parquet", pl.DataFrame({"row": [7], "smiles": ["CCO"]}))):
        path = tmp_path / name
        frame.write_parquet(path)
        provenance[name] = receipt.file_digest(path)
    manifest = tmp_path / "manifest.json"
    receipt.write(manifest, {"outputs": provenance})
    monkeypatch.setattr(teacher, "sealed_roster_fold",
                        lambda *_: ({"parts": [{"manifest": "fold"}]}, {"sha256": teacher.ROSTER_SHA256}))
    monkeypatch.setattr(teacher, "TRUTH_DRAWINGS", provenance["smiles.parquet"])
    source = SimpleNamespace(packed=tmp_path / "packed", members=members)
    cells, _ = teacher.admit_slate(slate, source, tmp_path, 0)
    assert cells["row"].to_list() == [7, None]
    assert cells["spectra"].to_list() == [[90, 91], [90, 91]]
    with pytest.raises(ValueError, match="exact signed same-formula offers"):
        teacher.admit_slate(slate.with_columns(smiles=pl.col("smiles").replace({"COC": "CO[CH3]"})),
                            source, tmp_path, 0)
    with pytest.raises(ValueError, match="signed physical truth"):
        teacher.admit_slate(slate.tail(1), source, tmp_path, 0)
