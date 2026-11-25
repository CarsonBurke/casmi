from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import parse_adduct
from casmi.forward.resident_data import sealed_stamp
from scripts.iso_rag.c1_census import read
from scripts.iso_rag.stage_eval import (
    _bind_acquisitions,
    _cross_adduct_copies,
    _physical_windows,
    _rank_donors,
    _score_chunks,
    _view,
    _w1_representative_rows,
    _Windows,
)


def test_blind_physical_windows_include_compatible_carriers_and_separate_collections():
    h = parse_adduct("[M+H]+")
    na = parse_adduct("[M+Na]+")
    q_mz, na_mz = 200 - h.neutral_mass(0), 200 - na.neutral_mass(0)
    meta = pl.DataFrame({
        "spec_row": range(7), "lib": ["gnps", "mona", "gnps_ext", "mona", "riken", "mona", "mona"],
        "high_res": [True] * 7, "mode": ["positive"] * 6 + ["negative"],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+Na]+", "unknown", "[M+H]+", "[M+Na]+", "[M+Na]+"],
        "precursor_mz": [q_mz, na_mz, na_mz, q_mz, q_mz + .01, na_mz + .03, na_mz],
    })
    windows = _physical_windows(meta, np.array([0]), meta[1:])
    assert sum(window.count for window in windows) == 2
    assert np.sort(np.concatenate([window.prospective() for window in windows])).tolist() == [1, 4]
    assert sorted(row for window in windows for batch in window.chunks(1) for row in batch.iter_rows()) == [
        (0, 1), (0, 4),
    ]


def test_carrier_change_cannot_hide_containment_copy_beyond_raw_precursor_window():
    a = np.arange(10, dtype=np.float64) + 50
    store = SimpleNamespace(precursor_mz=np.array([201., 223., 223.]), mz=np.concatenate([a, a, a + .1]),
                            intensity=np.ones(30, dtype=np.float32), peak_off=np.array([0, 10, 20, 30]))
    pairs = pl.DataFrame({"query_row": [0, 0], "lib_row": [1, 2]})
    assert _cross_adduct_copies(pairs, store).select("query_row", "reference_row").rows() == [(0, 1)]


def test_cached_donors_need_entire_native_acquisition_set_and_bind_physical_owners():
    bags = pl.DataFrame({"bag_id": [3, 4], "qid": [7, 7], "spectra": [[9, 2], [9, 2]],
                         "bag_has_truth": [True, False]})
    ancestors = pl.DataFrame({"qid": [7], "spectra": [[2, 9]]})
    donors = pl.DataFrame({
        "qid": [7, 7, 7], "lib_row": [1, 2, 0], "query_row": [2, 9, 9],
        "mol_id": [101, 102, 100], "sim": [.8, .5, .8],
        "metric_key": ["A" * 14, "B" * 14, "A" * 14], "exact_eligible": [False, False, True],
    })
    assert _bind_acquisitions(bags, ancestors, donors).equals(donors)
    with pytest.raises(ValueError, match="acquisitions differ"):
        _bind_acquisitions(bags, pl.DataFrame({"qid": [7], "spectra": [[2, 9, 15]]}), donors)
    with pytest.raises(ValueError, match="outside its native bag"):
        _bind_acquisitions(bags, ancestors, donors.with_columns(query_row=pl.lit(15)))

    class FixtureLibrary:
        mol_id = np.array([100, 101, 102])

        def __len__(self):
            return len(self.mol_id)

    library = FixtureLibrary()
    structures = pl.DataFrame({"mol_id": [100, 101, 102], "formula": ["C2H6"] * 3, "smiles": ["CC"] * 3})
    picks, _ = _rank_donors(bags, donors, structures, library)
    a = picks.filter(bag_id=3).drop("bag_id")
    assert a.equals(picks.filter(bag_id=4).drop("bag_id"))
    assert a.select("lib_row", "exact_eligible").rows() == [(0, True), (2, False)]
    with pytest.raises(ValueError, match="different physical owner"):
        _rank_donors(bags, donors.with_columns(mol_id=pl.lit(666)), structures, library)


def test_graph_view_pins_unsealed_header_without_mutating_native_evidence(tmp_path):
    table, query = tmp_path / "native", tmp_path / "raw"
    (table / "packed").mkdir(parents=True)
    (table / "table.parquet").write_text("frozen row map")
    (table / "packed/atom_off.npy").write_text("frozen payload")
    packed = table / "packed/packed.json"
    receipt.write(packed, {"molecules": 8})
    receipt.write(table / "build.json", {"store": "data/corpus/spectra_store"})
    physical = {"table_files": {str(path.relative_to(table)): sealed_stamp(path)
                                for path in (packed, table / "packed/atom_off.npy")}}
    view = _view(table, query, physical, tmp_path / "out")
    replacement = read(view / "packed/packed.json")
    assert replacement["rows_id"] == read(view / "build.json")["rows_id"]
    assert read(view / "build.json")["store"] == str(query)
    assert read(packed) == {"molecules": 8}
    assert (view / "packed/atom_off.npy").resolve() == table / "packed/atom_off.npy"


def test_w1_graph_drawings_follow_the_signed_physical_representative():
    native = pl.DataFrame({
        "row": [4, 4, 4, 4, 5],
        "qid": [18, 10, 19, 11, 10],
        "ik14": ["a", "a", "a", "a", "b"],
        "source": ["w1", "w1-rest", "w1-rest", "w1-rest", "w1"],
        "source_row": [1, 7, 7, 8, 2],
    })
    projection = native.select("source", "source_row", "row").unique()
    # Rest precedes W1 in the released graph builder, regardless of the raw
    # row number. Its earliest physical row supplies the archived drawings.
    actual = _w1_representative_rows(native, projection).sort("row", "qid")
    assert actual.rows() == [(4, 10, "a"), (4, 19, "a"), (5, 10, "b")]
    with pytest.raises(ValueError, match="physical graph projection"):
        _w1_representative_rows(native, projection.filter(source_row=7))


def test_chunk_compaction_keeps_full_distinct_key_order_and_exact_tie(monkeypatch):
    original = _Windows.chunks
    monkeypatch.setattr(_Windows, "chunks", lambda self: original(self, 2))
    monkeypatch.setattr("scripts.iso_rag.stage_eval._pair_sims", lambda q, r, *_: (
        np.array([.95, .98, .94, .93, .92, .97, .89, .88])[r] + .02 * q,
        np.zeros(len(q)),
    ))
    windows = (
        _Windows(np.array([0]), np.arange(5), np.array([0]), np.array([5])),
        _Windows(np.array([1]), np.arange(5, 8), np.array([0]), np.array([3])),
    )
    # The row-1 cached analog repeats an exact candidate's physical pair and
    # score, so the true exact bit must survive the global tie.
    cached = pl.DataFrame({"qid": [7, 8], "query_row": [0, 0], "lib_row": [5, 1]})
    qmap = pl.DataFrame({"query_row": [0, 0, 1], "qid": [7, 8, 7]})
    owners = np.arange(100, 108)
    flags = np.zeros(8, bool)
    flags[2] = True
    library = SimpleNamespace(mol_id=owners, mz=None, intensity=None, peak_off=None, precursor_mz=None)
    identity = pl.DataFrame({"mol_id": owners, "metric_key": [key * 14 for key in "AABCDEFG"]})
    selected, scored = _score_chunks(windows, cached, qmap, library, flags, identity)
    assert scored == 9
    assert selected.filter(qid=7).select("lib_row", "exact_eligible").rows() == [
        (5, True), (1, True), (3, True), (4, True),
    ]
    assert selected.filter(qid=8).select("lib_row", "exact_eligible").rows() == [
        (1, True), (3, True), (4, True),
    ]
