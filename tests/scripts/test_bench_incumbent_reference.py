import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

from casmi.analogs import MAX_TOL_DA, _search_chunk
from scripts.bench.incumbent_reference import digest, load_hits, prefix_matches, veto_rows, withheld_owners
from scripts.bench.incumbent_reference import test_inputs as acquisition_digests


def test_signed_reference_rows_and_partial_owner_holdout(tmp_path: Path):
    reference = pl.DataFrame({"spec_id": [10, 12, 14, 19], "mol_id": [2, 2, 7, 9]})
    path = tmp_path / "held.parquet"
    held = reference[[0, 2]].with_columns(spectrum_row=pl.Series([0, 2], dtype=pl.UInt32))
    held.write_parquet(path)
    keep = np.ones(len(reference), bool)
    keep[veto_rows(path, reference, digest(path))] = False
    np.testing.assert_array_equal(withheld_owners(reference, keep), [7])

    held.with_columns(spec_id=pl.col("spec_id") + 1).write_parquet(path)
    with pytest.raises(ValueError, match="disagree with their original identities"):
        veto_rows(path, reference, digest(path))


def test_peak_prefix_checks_exact_bytes(tmp_path: Path):
    released, serving = tmp_path / "release.npy", tmp_path / "serving.npy"
    np.save(released, np.array([1.0, 0.0]))
    np.save(serving, np.array([1.0, 0.0, 9.0]))
    assert prefix_matches(released, serving)
    np.save(serving, np.array([1.0, -0.0, 9.0]))
    assert not prefix_matches(released, serving)


def test_hit_receipt_binds_peaks_and_reference(tmp_path: Path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "manifest.json").write_text("{}")
    test = tmp_path / "test"
    store = test / "spectra_store"
    store.mkdir(parents=True)
    for path in (test / "queries.parquet", *(store / name for name in (
            "meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy"))):
        path.write_bytes(b"acquisitions")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    table = pl.DataFrame({"qid": [0], "lib_row": [2]})
    table.write_parquet(evidence / "analogs.parquet")
    (evidence / "manifest.json").write_text(json.dumps({
        "reference": digest(reference / "manifest.json"),
        "test": acquisition_digests(test),
        "outputs": {"analogs.parquet": digest(evidence / "analogs.parquet")},
    }))
    assert load_hits(evidence, reference, test).equals(table)
    (store / "intensity.npy").write_bytes(b"new intensities")
    with pytest.raises(ValueError, match="different reference or blinded acquisition set"):
        load_hits(evidence, reference, test)


def test_analogue_mask_precedes_native_cutoff(tmp_path: Path):
    closest = np.array([[20.0, .5], [30.0, .5]], np.float32)
    next_best = np.array([[20.0, .5], [40.0, .5]], np.float32)
    last = np.array([[45.0, .5], [50.0, .5]], np.float32)

    def store(path, rows, spectra):
        path.mkdir()
        core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
        core.build_index([{"precursor_mz": 100.0, "peaks": peaks} for peaks in spectra])
        core.write(path)
        np.save(path / "mols.npy", np.asarray(rows) + 30)
        np.save(path / "rows.npy", rows)

    full, filtered = tmp_path / "full", tmp_path / "filtered"
    store(full, [0, 1, 2, 3], [closest, next_best, next_best, last])
    store(filtered, [1, 2, 3], [next_best, next_best, last])
    empty = [np.array([], np.int64)]
    unmasked = _search_chunk(full, [100.0], [closest], empty, empty, 1, 1)
    masked = _search_chunk(full, [100.0], [closest], empty, empty, 1, 1, np.array([0]))
    reindexed = _search_chunk(filtered, [100.0], [closest], empty, empty, 1, 1)
    np.testing.assert_array_equal(unmasked[0], [[30]])
    np.testing.assert_array_equal(masked[0], [[31]])
    np.testing.assert_array_equal(masked[0], reindexed[0])
    np.testing.assert_array_equal(masked[1], reindexed[1])
    assert np.load(full / "rows.npy")[masked[2][0, 0]] == np.load(filtered / "rows.npy")[reindexed[2][0, 0]]
