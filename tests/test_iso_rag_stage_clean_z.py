from types import SimpleNamespace

import polars as pl
import pytest

from casmi import receipt
from scripts.iso_rag.stage_clean_z import (
    ANALOG,
    PANELS_INPUT,
    SIMDATA,
    _deep_hits,
    dispositions,
    nominate,
    rank_keyed,
)


def test_native_projection_keeps_the_full_query_denominator():
    q = pl.DataFrame({"qid": [3, 7, 11, 13, 23], "spectra": [[10, 11], [11], [22], [], [12]]})
    native = pl.DataFrame({"qid": [3, 7, 13, 23], "spectra": [[10, 11], [10, 11], [3], [12]],
                           "native": ["z-np"] * 4})
    assert dispositions(q, native).select("qid", "status").rows() == [
        (3, "native_compatible"), (7, "changed_acquisitions"), (11, "missing_native_bucket"),
        (13, "scanless"), (23, "native_compatible"),
    ]
    with pytest.raises(ValueError, match="ambiguous"):
        dispositions(q, pl.concat([native, native.head(1)]))


def test_catalogue_nomination_cannot_pick_inserted_truths_and_deduplicates_keys():
    q = pl.DataFrame({"qid": [1], "formula": ["C2H6"]})
    native = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1, 2, 1],
        "ik14": ["truth", "b", "a", "c", "d", "other", "missing"],
        "isomer_row": [-1, 2, 3, 4, 5, 6, 7],
        "row": [8, 7, 9, 10, 11, 12, 13], "ok": [True, True, True, True, False, True, True],
    })
    scores = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1, 2, 1],
        "ik14": ["truth", "b", "a", "c", "d", "other", "missing"],
        "score": [99., 2., 2., 1., 95., 96., None],
    })
    picks = nominate(native, scores, q, width=3)
    assert picks["ik14"].to_list() == ["a", "b", "c"]
    keyed = picks.with_columns(
        key=pl.Series(["A" * 14, "A" * 14, "B" * 14]),
        smiles=pl.Series(["CC", "CC", "OO"]),
    )
    assert rank_keyed(keyed).select("ik14", "rank").rows() == [("a", 0), ("c", 1)]
    with pytest.raises(ValueError, match="omits"):
        nominate(native, scores.filter(pl.col("ik14") != "c"), q, width=3)


def test_deep_clean_z_donors_require_the_entire_signed_query_and_guard(tmp_path):
    archived = pl.DataFrame({"qid": [5, 7], "spectra": [[10, 20], [30, 40]]})
    native = archived.with_columns(
        spectra=pl.Series([[10, 20], [30]], dtype=pl.List(pl.Int64)),
    )
    folder, raw = PANELS_INPUT["clean-z"]
    query_path = tmp_path / SIMDATA / folder / "queries.parquet"
    meta_path = tmp_path / raw / "meta.parquet"
    for path in (query_path, meta_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        archived.write_parquet(path)
    index = tmp_path / "eval/analog_index/index.json"
    index.parent.mkdir(parents=True)
    receipt.write(index, {"definition": {"inputs": {}}, "generation": "sealed"})
    coverage = tmp_path / ANALOG
    coverage.parent.mkdir(parents=True)
    donors = coverage.with_name("clean-z-donors.parquet")
    pl.DataFrame({"qid": [5, 7], "query_row": [10, 30], "lib_row": [51, 52], "mol_id": [60, 61],
                  "metric_key": ["A" * 14, "B" * 14], "ref_formula": ["CH4", "C2H6"], "sim": [.8, .9],
                  "truth_tanimoto": [1., 1.]}).write_parquet(donors)
    guard = {"outer": "sealed"}
    receipt.write(coverage, {"guard": guard, "index": receipt.file_digest(index), "index_generation": "sealed",
                             "inputs": {"clean-z": {"queries.parquet": receipt.file_digest(query_path),
                                                    "spectrum_meta": receipt.file_digest(meta_path)}},
                             "outputs": {donors.name: receipt.file_digest(donors)}})
    analog = {"config": {"index_generation": "/flash/versions/sealed"}}
    library = SimpleNamespace(path=tmp_path)
    hits, proof = _deep_hits(tmp_path, native, library, analog, guard)
    assert hits.select("qid", "query_row").rows() == [(5, 10)]
    assert "truth_tanimoto" not in hits.columns
    assert proof["matched_queries"] == 1
    with pytest.raises(ValueError, match="reference guard"):
        _deep_hits(tmp_path, native, library, analog, {"outer": "other"})
