"""`casmi.data.held_panels`: the training exclusion holds a scan when its structure is held (by key, by guard
corpus row or by a held scaffold) or when the guard lists the scan itself, and refuses tables it was not bound to."""

import hashlib
import json

import polars as pl
import pytest

from casmi.data import held_panels
from casmi.data.held_panels import HeldSource, exclusion
from casmi.receipt import file_digest


def _write(df: pl.DataFrame, path) -> tuple:
    df.write_parquet(path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _scans(rows, spec_ids, owners) -> pl.DataFrame:
    """A reference scan table: the store's physical rows, their release IDs and owners."""
    return pl.DataFrame({"spectrum_row": pl.Series(rows, dtype=pl.UInt32), "spec_id": pl.Series(spec_ids, dtype=pl.UInt32),
                         "mol_id": pl.Series(owners, dtype=pl.UInt32)})


@pytest.fixture
def corpus(tmp_path):
    """Five structures; store rows 0-7. Structure 1 is a guard truth, 3 shares a held scaffold, row 6 is a listed
    reference scan of the otherwise free structure 4."""
    root = tmp_path / "corpus"
    (root / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"spec_id": pl.Series(range(8), dtype=pl.UInt32),
                  "mol_id": pl.Series([0, 1, 1, 2, 3, 3, 4, 0], dtype=pl.UInt32)}
                 ).write_parquet(root / "spectra_store/meta.parquet")
    pl.DataFrame({"mol_id": pl.Series(range(5), dtype=pl.UInt32), "key": ["K0", "K1", "K2", "K3", "K4"],
                  "formula": ["C6H6", "C3H8", "C6H6", "C5H5N", "C4H8"]}
                 ).write_parquet(root / "structures.parquet")
    return root


@pytest.fixture
def guard(tmp_path, monkeypatch):
    held = _write(pl.DataFrame({"mol_id": pl.Series([1], dtype=pl.UInt32), "key": ["K1"]}), tmp_path / "corpus.pq")
    scans = _write(_scans([6], [6], [4]), tmp_path / "scans.pq")
    scaffolds = _write(pl.DataFrame({"scaffold": ["c1ccccc1"]}), tmp_path / "scaffolds.pq")
    table = _write(pl.DataFrame({"mol_id": pl.Series(range(5), dtype=pl.UInt32),
                                 "key": ["K0", "K1", "K2", "K3", "K4"],
                                 "scaffold": ["", "C1CCCCC1", "C1CCNCC1", "c1ccccc1", ""]}),
                   tmp_path / "all_scaffolds.pq")
    monkeypatch.setattr(held_panels, "SCAFFOLDS", table)
    monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(held,), scans=(scans,),
                                                                    scaffolds=(scaffolds,))})
    return held, scans, scaffolds


def test_held_scans_follow_keys_scaffolds_and_listed_scans(corpus, guard):
    ex = exclusion(("g",), corpus)
    # K1 by guard row (rows 1, 2), K3 by scaffold (rows 4, 5), row 6 listed; K0's acyclic "" scaffold is not held.
    assert ex.spectra.tolist() == [False, True, True, False, True, True, True, False]
    assert ex.mols.tolist() == [1, 3]
    assert sorted(ex.keys.to_list()) == ["K1", "K3"]


def test_no_panels_hold_nothing(corpus, guard):
    ex = exclusion((), corpus)
    assert not ex.spectra.any() and ex.mols.size == 0 and ex.keys.len() == 0


def test_a_rebuilt_table_fails_loudly(corpus, guard, monkeypatch):
    held, scans, scaffolds = guard
    pl.DataFrame({"spec_id": pl.Series([5, 6], dtype=pl.UInt32)}).write_parquet(scans[0])
    with pytest.raises(ValueError, match="sha256"):
        exclusion(("g",), corpus)


def test_an_empty_held_scaffold_is_refused(corpus, guard, tmp_path, monkeypatch):
    held, scans, _ = guard
    empty = _write(pl.DataFrame({"scaffold": ["c1ccccc1", ""]}), tmp_path / "bad.pq")
    monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(held,), scans=(scans,), scaffolds=(empty,))})
    with pytest.raises(ValueError, match="acyclic"):
        exclusion(("g",), corpus)


def test_a_held_row_must_match_its_corpus_record(corpus, guard, tmp_path, monkeypatch):
    _, scans, scaffolds = guard
    wrong = _write(pl.DataFrame({"mol_id": pl.Series([1], dtype=pl.UInt32), "key": ["K2"]}), tmp_path / "w.pq")
    monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(wrong,), scans=(scans,),
                                                                    scaffolds=(scaffolds,))})
    with pytest.raises(ValueError, match="corpus record"):
        exclusion(("g",), corpus)


def test_an_owner_outside_the_corpus_is_held_by_key(corpus, guard, tmp_path, monkeypatch):
    """Bench's supplement owners carry bench-local mol ids past the corpus's: their key holds the corpus scans of
    that key (K2: row 3) and their mol id is not reported as a corpus mol."""
    held, scans, scaffolds = guard
    owners = _write(pl.DataFrame({"mol_id": pl.Series([99, 98], dtype=pl.UInt32), "key": ["K2", "KX"]}),
                    tmp_path / "owners.pq")
    monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(held, owners), scans=(scans,),
                                                                    scaffolds=(scaffolds,))})
    ex = exclusion(("g",), corpus)
    assert ex.spectra.tolist() == [False, True, True, True, True, True, True, False]
    assert ex.mols.tolist() == [1, 3]
    assert sorted(ex.keys.to_list()) == ["K1", "K2", "K3", "KX"]


def test_a_missing_id_inside_the_corpus_range_is_refused(corpus, guard, tmp_path, monkeypatch):
    """Only ids past the corpus's are bench-local; a gap inside the corpus's range is a broken table."""
    held, _, scaffolds = guard
    for table in (corpus / "structures.parquet", corpus / "spectra_store/meta.parquet"):
        pl.read_parquet(table).filter(pl.col("mol_id") != 2).write_parquet(table)  # ids 0, 1, 3, 4 remain
    owners = _write(pl.DataFrame({"mol_id": pl.Series([2], dtype=pl.UInt32), "key": ["K2"]}), tmp_path / "o.pq")
    # No scan table: deleting store rows moves every physical row after them.
    monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(held, owners), scaffolds=(scaffolds,))})
    with pytest.raises(ValueError, match="id range"):
        exclusion(("g",), corpus)


def test_several_scan_tables_are_unioned(corpus, guard, tmp_path, monkeypatch):
    held, scans, scaffolds = guard
    more = _write(_scans([0], [0], [0]), tmp_path / "more.pq")
    monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(held,), scans=(scans, more),
                                                                    scaffolds=(scaffolds,))})
    ex = exclusion(("g",), corpus)
    assert ex.spectra.tolist() == [True, True, True, False, True, True, True, False]


def test_the_bound_series_guard_tables_are_the_ones_on_disk():
    paths = [t for src in held_panels.PANELS.values()
             for t in (*src.corpus, *src.scans, *src.scaffolds, *src.keys, *src.identity_formulas)]
    paths.extend(src.manifest for src in held_panels.PANELS.values() if src.manifest is not None)
    paths.append(held_panels.SCAFFOLDS)
    if not all(path.exists() for path, _ in paths):
        pytest.skip("series guard tables are not present")
    for path, sha in paths:
        assert held_panels._bound(path, sha) == path
    assert all(name in held_panels.PANELS for name in held_panels.CLEAN_SERIES)


def test_listed_scans_are_found_by_store_row_and_checked_against_both_identities(corpus, guard, tmp_path,
                                                                               monkeypatch):
    """A listed scan is the store row its spectrum_row names, where its release ID and owner must agree; a row past
    the store's end must be a scan the store does not hold."""
    held, _, scaffolds = guard
    meta = pl.read_parquet(corpus / "spectra_store/meta.parquet")
    meta.with_columns(spec_id=pl.col("spec_id") + 100).write_parquet(corpus / "spectra_store/meta.parquet")

    def ex(table):
        monkeypatch.setattr(held_panels, "PANELS", {"g": HeldSource(corpus=(held,), scans=(_write(table, tmp_path / "l.pq"),),
                                                                        scaffolds=(scaffolds,))})
        return exclusion(("g",), corpus)

    # Row 6 (release ID 106, structure 4) and a scan the store lacks, past its end.
    assert ex(_scans([6, 9], [106, 999], [4, 4])).spectra.tolist() == [False, True, True, False, True, True, True, False]
    for bad in (_scans([6], [6], [4]),  # the physical row as if it were the release ID (wpack2's spec_id)
                _scans([6], [106], [3]),  # another owner
                _scans([6], [None], [4]),  # an unresolved release identity
                _scans([7], [107], [0]).with_columns(spectrum_row=pl.lit(-1)),  # negative index names no row
                _scans([9], [106], [4])):  # past the end, yet in the store
        with pytest.raises(ValueError, match="spectrum_row|past the store"):
            ex(bad)


def test_whole_source_guard_holds_keys_and_copies_with_formula_aliases_for_identity_only(corpus, guard, tmp_path,
                                                                                      monkeypatch):
    benched = tmp_path / "bench"
    benched.mkdir()
    measured = _write(pl.DataFrame({"mol_id": pl.Series([4], dtype=pl.UInt32), "key": ["K4"]}), benched / "owners.pq")
    keys = _write(pl.DataFrame({"key": ["K2", "KX"]}), benched / "keys.pq")
    formulas = _write(pl.DataFrame({"formula": ["C6H6"]}), benched / "identity-formulas.pq")
    scans = _write(_scans([0], [0], [0]), benched / "copies.pq")
    name = held_panels.WHOLE_SOURCE
    path = benched / "manifest.json"
    manifest = {
        "format": 1,
        "guard": name,
        "formula_veto": False,
        "outputs": {p.name: file_digest(p) for p, _ in (measured, keys, formulas, scans)},
        "release": {f"corpus/{f}": file_digest(corpus / f) for f in ("spectra_store/meta.parquet", "structures.parquet")},
    }
    path.write_text(json.dumps(manifest))
    whole = HeldSource(corpus=(measured,), scans=(scans,), keys=(keys,), identity_formulas=(formulas,),
                       manifest=(path, file_digest(path)["sha256"]))
    old = held_panels.PANELS["g"]
    monkeypatch.setattr(held_panels, "PANELS", {held_panels.SERIES: old, name: whole})
    old, clean = exclusion(corpus=corpus), exclusion(held_panels.CLEAN_SERIES, corpus=corpus)
    assert old.spectra.tolist() == [False, True, True, False, True, True, True, False]
    assert old.identity_formulas.is_empty()
    # K0 shares K2's formula, but only its listed copy is held. KX is retained as an external metric key.
    assert clean.spectra.tolist() == [True, True, True, True, True, True, True, False]
    assert clean.mols.tolist() == [1, 2, 3, 4]
    assert sorted(clean.keys) == ["K1", "K2", "K3", "K4", "KX"]
    assert clean.identity_formulas.to_list() == ["C6H6"]

    meta = corpus / "spectra_store/meta.parquet"
    pl.read_parquet(meta).with_columns(pl.col("spec_id") + 1).write_parquet(meta)
    with pytest.raises(ValueError, match="sha256"):
        exclusion((name,), corpus=corpus)
