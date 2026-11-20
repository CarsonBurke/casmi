"""GeMS copy exclusion and admitted dataset scoring on controlled spectra."""

import numpy as np
import pytest

from scripts.probes import gems


def test_hdf5_scan_honors_source_masks_and_copy_screen(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "gems.hdf5"
    peaks = np.array([[100.0, 200.0, 300.0, 400.0], [4.0, 3.0, 2.0, 1.0]])
    with h5py.File(path, "w") as handle:
        handle.create_dataset("spectrum", data=np.stack([peaks] * 3), chunks=(1, 1, 1))
        handle["precursor_mz"] = np.full(3, 500.0)
        handle["charge"] = np.ones(3, np.int8)
        handle["name"] = ["MSV000000001_run", "MSV000000002_run", "MSV000000003_run"]
    q = gems.Observations(
        precursor=np.array([500.0, 500.0]), qid=np.array([0, 1]), sid=np.array([11, 12]),
        charge=np.ones(2, np.int16), positive=np.array([True, False]),
        raw_off=np.array([0, 4, 8]), raw_mz=np.tile(peaks[0], 2),
        raw_i=np.tile(peaks[1] / np.linalg.norm(peaks[1]), 2),
        top_mz=np.tile(peaks[0], (2, 1)), top_w=np.tile(np.sqrt(peaks[1] / peaks[1].sum()), (2, 1)),
        top_n=np.full(2, 4),
    )
    admitted = gems.Dataset("Untargeted study", frozenset(), frozenset(), None)
    denied = gems.Dataset("Flagged source", frozenset(), frozenset(), "disallowed_source_mention")
    hits, copies, counts, _ = gems.scan(path, q, {1: admitted, 2: denied}, 1)
    assert list(hits) == [(0, 1)]
    assert hits[(0, 1)][0] == pytest.approx(1)
    assert copies[(1, 1)] == (0, 11, 0)
    assert counts["copy_pairs"] == 2  # Negative scans still screen for source overlap.
    assert counts["withheld_disallowed_source_mention_candidate_rows"] == 1
    assert counts["withheld_unattributed_candidate_rows"] == 1


def test_metadata_binomials_and_source_exclusion(tmp_path):
    path = tmp_path / "sources.tsv"
    path.write_text("dataset\ttitle\tdescription\tspecies_resolved\tspecies\n"
                    "MSV000000001\tStudy\tUntargeted data\tArabidopsis thaliana (NCBITaxon:3702)###Bacillus sp.\tNCBITaxon:3702\n"
                    "MSV000000002\tOpen title\tSpectra derived from MassBank\t\t\n"
                    "MSV000000003\tOpen title\tContains NIST collection spectra\t\t\n")
    result = gems.metadata(path)
    assert result[1].species == {"arabidopsis thaliana"}
    assert result[1].genera == {"arabidopsis", "bacillus"}
    assert [result[i].exclusion for i in (1, 2, 3)] == [None, "eval_source_mention", "disallowed_source_mention"]


def test_taxonomy_uses_competition_key_rivals_with_native_aliases(tmp_path, monkeypatch):
    import polars as pl

    monkeypatch.setattr(gems, "EVAL", tmp_path)
    monkeypatch.setattr(gems, "CORPUS", tmp_path)
    monkeypatch.setattr(gems, "TAXA", tmp_path / "taxa.parquet")
    queries = pl.DataFrame({"qid": [0], "mol_id": [198], "key": ["truth"], "formula": ["F"]})
    pl.DataFrame({"qid": [0, 0, 0, 0], "metric_key": ["same", "same", "wrong_formula", "writer_only"],
                  "ik14": ["a", "b", "c", "d"], "formula": ["F", "F", "G", "F"],
                  "source": ["listed", "listed", "listed", "written"]}).write_parquet(tmp_path / "rows.parquet")
    pl.DataFrame({"mol_id": [198], "train_ik14s": [["e"]]}).write_parquet(tmp_path / "structures.parquet")
    pl.DataFrame({"ik14": ["a", "b", "e"], "species": [["Plant alpha"], ["Plant zeta"], ["Plant beta"]],
                  "genus": [["Plant"]] * 3}).write_parquet(tmp_path / "taxa.parquet")
    data = gems.taxonomy_candidates(queries)
    assert data["metric_key"].to_list() == ["same", "truth"]
    assert set(data["species"][0]) == {"Plant alpha", "Plant zeta"}
    assert list(data["species"][1]) == ["Plant beta"]
