import hashlib

import polars as pl
import pytest

from casmi.data import held_panels
from casmi.data.held_panels import HeldSource, exclusion


def bound(path, frame):
    frame.write_parquet(path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Five structures; store rows whose release IDs (spec_id) are not their row numbers."""
    store = tmp_path / "corpus" / "spectra_store"
    store.mkdir(parents=True)
    pl.DataFrame({"spec_id": [10, 11, 20, 30, 31, 40, 50, 60], "mol_id": [1, 1, 2, 3, 3, 4, 5, 5]},
                 schema={"spec_id": pl.UInt32, "mol_id": pl.UInt32}).write_parquet(store / "meta.parquet")
    pl.DataFrame({"mol_id": [1, 2, 3, 4, 5], "key": ["A", "B", "C", "D", "E"],
                  "formula": ["F1", "F2", "F3", "F3", "F5"]},
                 schema={"mol_id": pl.UInt32, "key": pl.String, "formula": pl.String}).write_parquet(
        tmp_path / "corpus" / "structures.parquet")
    monkeypatch.setattr(held_panels, "SCAFFOLDS", bound(tmp_path / "scaffolds.parquet", pl.DataFrame(
        {"mol_id": [1, 2, 3, 4, 5], "key": ["A", "B", "C", "D", "E"], "scaffold": ["s1", "s2", "s3", "s3", ""]},
        schema={"mol_id": pl.UInt32, "key": pl.String, "scaffold": pl.String})))
    return tmp_path


def panel(tmp, monkeypatch, owners_known=(True, False)):
    """Held: structure A by key, an owner B with a corpus record and an owner Z without one, scaffold s3 (C and D)
    and the scan with release ID 50 (store row 6; its spectrum_row is another table's row, 7 here)."""
    src = HeldSource(
        corpus=(bound(tmp / "held.parquet", pl.DataFrame({"mol_id": [1], "key": ["A"]},
                                                         schema={"mol_id": pl.UInt32, "key": pl.String})),
                bound(tmp / "owners.parquet", pl.DataFrame(
                    {"mol_id": [2, 99], "key": ["B", "Z"], "has_corpus_row": list(owners_known)},
                    schema={"mol_id": pl.UInt32, "key": pl.String, "has_corpus_row": pl.Boolean}))),
        scans=(bound(tmp / "scans.parquet", pl.DataFrame({"spec_id": [50], "spectrum_row": [7]},
                                                         schema={"spec_id": pl.UInt32, "spectrum_row": pl.UInt32})),),
        scaffolds=bound(tmp / "sc.parquet", pl.DataFrame({"scaffold": ["s3"]})))
    monkeypatch.setattr(held_panels, "PANELS", {"p": src})


def test_exclusion_holds_structures_keys_and_scans_by_release_id(corpus, monkeypatch):
    panel(corpus, monkeypatch)
    ex = exclusion(("p",), corpus / "corpus")
    # Rows of A (0, 1), B (2), C (3, 4), D (5), and the scan released as 50 (row 6); E's other scan (row 7) trains.
    assert ex.spectra.tolist() == [True] * 7 + [False]
    assert ex.mols.tolist() == [1, 2, 3, 4]
    assert ex.keys.to_list() == ["A", "B", "C", "D", "Z"]  # Z: held by key alone
    assert ex.formulas.to_list() == ["F1", "F2", "F3"]


def test_exclusion_refuses_an_owner_table_that_disagrees_with_the_corpus(corpus, monkeypatch):
    panel(corpus, monkeypatch, owners_known=(True, True))  # Z claims a corpus record it has not
    with pytest.raises(ValueError, match="has_corpus_row"):
        exclusion(("p",), corpus / "corpus")


def test_exclusion_refuses_a_rebuilt_table(corpus, monkeypatch):
    panel(corpus, monkeypatch)
    pl.DataFrame({"scaffold": ["s3", "s1"]}).write_parquet(corpus / "sc.parquet")
    with pytest.raises(ValueError, match="sha256"):
        exclusion(("p",), corpus / "corpus")
