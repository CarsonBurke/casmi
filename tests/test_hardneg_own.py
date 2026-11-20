"""Archive rows identify physical corpus views and teacher-forced token sequences."""

import numpy as np
import polars as pl
import pytest

from scripts.hardneg import own


def test_peak_witness_follows_packed_to_corpus_row(tmp_path, monkeypatch):
    corpus, pack = tmp_path / "corpus", tmp_path / "pack"
    raw = corpus / "spectra_store"
    raw.mkdir(parents=True)
    pack.mkdir()
    arrays = {
        raw: {
            "peak_off": [0, 2, 4],
            "mz": [50.0, 60.0, 90.0, 100.0],
            "intensity": [1.0, 4.0, 4.0, 1.0],
            "ce": [[5.0], [10.0]],
        },
        pack: {
            "peak_off": [0, 2, 4],
            "p_mz": [90.0, 100.0, 50.0, 60.0],
            "p_w": [1.0, 0.5, 0.5, 1.0],
            "s_ce": [[10.0], [5.0]],
        },
    }
    for directory, store in arrays.items():
        for name, values in store.items():
            np.save(directory / f"{name}.npy", np.array(values))
    monkeypatch.setattr(own, "CORPUS", corpus)
    monkeypatch.setattr(own, "PACK", pack)
    rows = pl.DataFrame({"pack_row": [0, 1], "spec_id": [1, 0]})
    assert own.peak_witness(rows)["views"] == 2
    with pytest.raises(ValueError, match="mass mismatch"):
        own.peak_witness(rows.with_columns(spec_id=pl.col("pack_row")))


def test_reader_spelling_is_bound_to_physical_archive_row(tmp_path, monkeypatch):
    monkeypatch.setattr(own, "ARCHIVE", tmp_path)
    monkeypatch.setattr(own, "PACK", tmp_path)
    (tmp_path / "vocab.json").write_text('{"tokens":["<pad>","<bos>","<eos>","C","N","="]}')
    np.save(tmp_path / "off.npy", np.array([0, 3, 8]))
    np.save(tmp_path / "tok.npy", np.array([1, 3, 2, 1, 4, 5, 3, 2], np.uint8))
    rows = pl.DataFrame({"archive_row": [1, 0], "smiles": ["another spelling", "C"]})
    scored = own.scored_drawings(rows)
    assert scored["scored_smiles"].to_list() == ["N=C", "C"]
    assert scored["smiles"].to_list() == ["another spelling", "C"]


def test_conflict_issuing_successor_vetoes_whole_original_bags(tmp_path, monkeypatch):
    base = tmp_path / "staging"
    base.mkdir()
    store = tmp_path / "corpus" / "spectra_store"
    store.mkdir(parents=True)
    pl.DataFrame({"mol_id": [0, 0, 1, 1, 2]}).write_parquet(store / "meta.parquet")
    monkeypatch.setattr(own, "CORPUS", store.parent)
    group = tmp_path / "group.npy"
    np.save(group, np.array([0, 1, 0, 3, 4]))
    monkeypatch.setattr(own, "mirror_groups", lambda: group)
    bags = pl.DataFrame(
        {
            "mol": [0, 1, 2],
            "truth_key": ["a", "b", "c"],
            "contest": [0, 1, 2],
            "spectra": [[0, 1], [2, 3], [4]],
        }
    )
    bags.write_parquet(base / "bags.parquet")
    pl.DataFrame({"spectrum_row": pl.Series([], dtype=pl.UInt32)}).write_parquet(
        base / "excluded_spectra.parquet"
    )
    pl.DataFrame({"metric_key": pl.Series([], dtype=pl.String)}).write_parquet(base / "excluded_keys.parquet")
    hashes = {
        name: own.file_digest(base / f"{name}.parquet")
        for name in ["bags", "excluded_keys", "excluded_spectra"]
    }
    own.write_json(base / "bag_binding.json", {"archived_bags": 3, "guards_and_bags": hashes})
    out, info = own.clean_registry(base)
    assert info["conflicting_bag_rows"] == [0, 1]
    assert pl.read_parquet(out / "bags.parquet")["mol"].to_list() == [2]
    assert pl.read_parquet(out / "excluded_spectra.parquet")["spectrum_row"].to_list() == [0, 2]
    assert own.file_digest(base / "bags.parquet") == hashes["bags"]
    assert own.clean_registry(base) == (out, info)
