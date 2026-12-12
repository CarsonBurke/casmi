"""Synthetic selected/full CPU input composition; no neural forward or featurization."""

import hashlib
import pickle
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward.data import BatchShape, Collator, MoleculeSource
from casmi.forward.spectrum_subset import SpectrumSubset, exact_cache_rows
from casmi.molstore import MAX_K
from casmi.spectra import MAX_CE_VALUES, SpectrumStore


def seal(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "spectra"
    path.mkdir()
    (path / "adducts.txt").write_text("[M+H]+")
    n = 5
    mz = np.tile(np.array([3.0, 10.0, 17.0386], np.float64), n)
    intensity = np.tile(np.array([0.2, 0.4, 1.0], np.float32), n)
    off = np.arange(n + 1, dtype=np.int64) * 3
    ce = np.full((n, MAX_CE_VALUES), np.nan, np.float32)
    ce.view(np.uint32)[:] = 0x7FC01234  # Noncanonical NaN payloads must survive the copy.
    ce[:, 0] = np.arange(n, dtype=np.float32) * 10 + 10
    for name, value in [("mz", mz), ("intensity", intensity), ("peak_off", off), ("ce", ce)]:
        np.save(path / f"{name}.npy", value)
    table = pa.table(
        {
            "spec_id": pa.array([400, 902, 44, 800, 177], type=pa.uint32()),
            "mol_id": pa.array([10, 11, 12, 13, 14], type=pa.uint32()),
            "precursor_mz": pa.array([17.0386] * n, type=pa.float64()),
            "adduct_id": pa.array([0] * n, type=pa.int16()),
            "lib_id": pa.array([0] * n, type=pa.int8()),
            "domain_id": pa.array([0] * n, type=pa.int8()),
            "high_res": [True] * n,
            "extra_source_note": ["a", "b", "c", "d", "e"],
            "nullable_extra": [None, "x", None, "y", None],
        }
    )
    pq.write_table(table, path / "meta.parquet", row_group_size=2)
    return path, seal(path / "adducts.txt")


def toy_molecule():
    formula = np.zeros((1, len(ELEMENTS)), np.int16)
    formula[0, ELEMENT_INDEX["C"]] = 1
    formula[0, ELEMENT_INDEX["H"]] = 4
    store = SimpleNamespace(
        atom_off=np.array([0, 1]),
        atoms=lambda i: np.zeros((1, 9), np.uint8),
        bond_arrays=lambda i: (np.empty((0, 2), np.int32), np.empty((0, 3), np.uint8)),
        formula_table=lambda i: (formula, np.array([16.0313], np.float64)),
        fragments=lambda i: (
            np.array([1], np.uint64),
            np.array([0], np.uint64),
            np.array([0], np.uint8),
            np.full((1, MAX_K), -1, np.int32),
            np.array([0], np.int32),
        ),
    )
    return MoleculeSource(store, 0)


def test_full_and_subset_collators_have_exact_same_input_bytes(store):
    path, vocab = store
    before = {
        name: seal(path / name)
        for name in ["meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "adducts.txt"]
    }
    full = SpectrumStore(path)
    view = SpectrumSubset(path, [3, 1], expected_vocabulary_sha256=vocab, batch_size=1)
    assert view.positions.tolist() == [3, 1]
    assert view.position_witness.to_dicts() == [
        {"dense_index": 0, "physical_position": 3, "raw_spec_id": 800},
        {"dense_index": 1, "physical_position": 1, "raw_spec_id": 902},
    ]
    assert view.meta.equals(full.meta[[3, 1]])
    assert view.ce.tobytes() == full.ce[[3, 1]].tobytes()
    request = [1, 3, 1]
    remapped = view.remap_positions(request)
    assert remapped == [1, 0, 1]
    shape = BatchShape(
        rows=2,
        row_len=8,
        mols=4,
        chunks=4,
        chunk_len=8,
        bonds=4,
        formulas=4,
        spectra=8,
        item_rows=8,
        pairs=8,
        peaks=8,
        edges=128,
    )
    source = toy_molecule()
    a = Collator(full, shape, max_peaks=2)([(source, request)])
    b = Collator(view, shape, max_peaks=2)([(source, remapped)])
    assert a["n_spectra"] == b["n_spectra"] == 3
    assert torch.equal(a["buf"], b["buf"])
    assert all(seal(path / name) == expected for name, expected in before.items())
    assert view.metadata_row_groups == (0, 1)
    assert view.metadata_rows_scanned == 4


@pytest.mark.parametrize("basis", [[1, 1], [True], [np.bool_(False)], [-1], [5], [902], [1.0]])
def test_invalid_basis_is_not_raw_id_lookup(store, basis):
    path, vocab = store
    with pytest.raises(ValueError):
        SpectrumSubset(path, basis, expected_vocabulary_sha256=vocab)


def test_explicit_request_remap_preserves_duplicates_and_rejects_unknowns(store):
    path, vocab = store
    view = SpectrumSubset(path, [4, 1], expected_vocabulary_sha256=vocab)
    assert view.remap_queries({7: [1, 4, 1], 8: [4]}) == {7: [1, 0, 1], 8: [0]}
    for request in ([0], [902], [True], [-1]):
        with pytest.raises(ValueError):
            view.remap_positions(request)
    with pytest.raises(TypeError):
        view.physical_to_dense[1] = 8
    with pytest.raises(ValueError):
        view.ce[0, 0] = 0
    with pytest.raises(ValueError):
        view.peaks(-1)


def test_small_basis_reads_only_intersecting_metadata_groups(store):
    path, vocab = store
    view = SpectrumSubset(path, [4], expected_vocabulary_sha256=vocab, batch_size=1)
    assert view.metadata_row_groups == (2,)
    assert view.metadata_rows_scanned == 1
    assert view.meta["extra_source_note"].to_list() == ["e"]


def test_view_pickles_as_small_arrays_with_readonly_restored(store):
    path, vocab = store
    view = SpectrumSubset(path, [3, 1], expected_vocabulary_sha256=vocab)
    clone = pickle.loads(pickle.dumps(view))
    assert clone.remap_positions([1, 3, 1]) == [1, 0, 1]
    assert clone.ce.tobytes() == view.ce.tobytes()
    assert not isinstance(clone.mz, np.memmap)
    assert not clone.ce.flags.writeable


def test_empty_subset_keeps_schema_and_no_metadata_payload(store):
    path, vocab = store
    view = SpectrumSubset(path, [], expected_vocabulary_sha256=vocab)
    assert len(view) == 0 and view.meta.height == 0
    assert view.peak_off.tolist() == [0] and view.ce.shape == (0, MAX_CE_VALUES)
    assert view.metadata_rows_scanned == 0 and view.metadata_row_groups == ()


def test_source_dtype_vocabulary_and_payload_caps_fail_closed(store):
    path, vocab = store
    with pytest.raises(ValueError, match="seal"):
        SpectrumSubset(path, [0], expected_vocabulary_sha256="forged")
    with pytest.raises(ValueError, match="byte cap"):
        SpectrumSubset(path, [0], expected_vocabulary_sha256=vocab, max_selected_bytes=1)
    np.save(path / "mz.npy", np.arange(15, dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        SpectrumSubset(path, [0], expected_vocabulary_sha256=vocab)


def test_opaque_duplicate_nullable_raw_ids_preserve_exact_physical_composition(store):
    path, vocab = store
    meta = pq.read_table(path / "meta.parquet").to_pydict()
    meta["spec_id"] = ["first", "shared", "other", "shared", None]
    pq.write_table(pa.table(meta), path / "meta.parquet", row_group_size=2)
    full = SpectrumStore(path)
    view = SpectrumSubset(path, [4, 1, 3], expected_vocabulary_sha256=vocab, batch_size=1)
    assert view.meta.equals(full.meta[[4, 1, 3]])
    assert view.position_witness["raw_spec_id"].to_list() == [None, "shared", "shared"]
    assert view.position_witness["raw_spec_id"].dtype == view.meta["spec_id"].dtype
    physical = [1, 3, 4, 1]
    assert view.remap_positions(physical) == [1, 2, 0, 1]
    shape = BatchShape(
        rows=2,
        row_len=8,
        mols=4,
        chunks=4,
        chunk_len=8,
        bonds=4,
        formulas=4,
        spectra=8,
        item_rows=8,
        pairs=8,
        peaks=16,
        edges=128,
    )
    source = toy_molecule()
    a = Collator(full, shape, max_peaks=2)([(source, physical)])
    b = Collator(view, shape, max_peaks=2)([(source, view.remap_positions(physical))])
    assert torch.equal(a["buf"], b["buf"])


def test_missing_raw_id_column_is_not_invented_as_physical_identity(store):
    path, vocab = store
    table = pq.read_table(path / "meta.parquet").drop(["spec_id"])
    pq.write_table(table, path / "meta.parquet", row_group_size=2)
    full = SpectrumStore(path)
    view = SpectrumSubset(path, [3, 1], expected_vocabulary_sha256=vocab)
    assert view.meta.equals(full.meta[[3, 1]])
    assert view.position_witness.columns == ["dense_index", "physical_position"]


def test_exact_cache_map_preserves_order_duplicates_and_original_spellings(tmp_path):
    path = tmp_path / "selected-map.parquet"
    pq.write_table(
        pa.table(
            {
                "smiles": pa.array(["CCO", "N"], type=pa.large_string()),
                "cache_row": pa.array([123, 9], type=pa.int64()),
            }
        ),
        path,
    )
    rows = exact_cache_rows(path, seal(path), ["N", "CCO", "N"])
    assert rows.tolist() == [9, 123, 9] and not rows.flags.writeable
    with pytest.raises(ValueError, match="unknown"):
        exact_cache_rows(path, seal(path), ["OCC"])
    with pytest.raises(ValueError, match="seal"):
        exact_cache_rows(path, "forged", ["CCO"])


@pytest.mark.parametrize("keys,rows", [(["CC", "CC"], [0, 1]), (["CC"], [True]), (["CC"], [-1])])
def test_exact_map_rejects_ambiguous_bool_or_negative_rows(tmp_path, keys, rows):
    path = tmp_path / "map.parquet"
    pq.write_table(pa.table({"smiles": keys, "cache_row": rows}), path)
    with pytest.raises(ValueError):
        exact_cache_rows(path, seal(path), ["CC"])


@pytest.mark.parametrize(
    "name,dtype", [("ce", np.float64), ("intensity", np.float64), ("peak_off", np.int32)]
)
def test_remaining_array_dtypes_are_exact_not_silently_cast(store, name, dtype):
    path, vocab = store
    original = np.load(path / f"{name}.npy")
    np.save(path / f"{name}.npy", original.astype(dtype))
    with pytest.raises(ValueError, match="dtype"):
        SpectrumSubset(path, [1], expected_vocabulary_sha256=vocab)


def test_concurrent_source_change_is_not_published_as_a_consistent_view(store, monkeypatch):
    path, vocab = store
    original = SpectrumSubset._metadata

    def changing(*args):
        result = original(*args)
        np.save(path / "ce.npy", np.zeros((5, MAX_CE_VALUES), np.float32))
        return result

    monkeypatch.setattr(SpectrumSubset, "_metadata", staticmethod(changing))
    with pytest.raises(ValueError, match="changed"):
        SpectrumSubset(path, [1, 3], expected_vocabulary_sha256=vocab)
