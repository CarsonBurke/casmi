import json

import numpy as np
import polars as pl
import pytest

from casmi.action_evidence.provenance import (
    digest,
    publish,
    stamp,
    supervision,
    verify,
    verify_metric_universe,
)


def population():
    # Raw spectrum IDs differ from store positions. Exclusion [1] removes raw ID99.
    meta = pl.DataFrame({"spec_id": [8, 99, 105, 110, 200, 201, 202],
                         "mol_id": [0, 1, 2, 3, 4, 5, 6], "lib": ["mona"] * 7,
                         "adduct_id": [0, 0, 0, 0, -1, 0, 0],
                         "n_peaks": [4, 4, 4, 4, 4, 1, 4],
                         "ppm": [0., 0., 0., 0., 0., 0., 21.], "high_res": [True] * 7})
    structures = pl.DataFrame({"mol_id": range(7), "key": list("ABCDEFG")})
    return meta, structures


def test_original_positional_masks_and_conservative_selection_union():
    meta, structures = population()
    result = supervision(meta, structures, np.array([0, 0, 0, 2, 0, 0, 0]),
                         np.array([2]), np.array([1]), pl.DataFrame({"metric_key": ["A", "C"]}),
                         {"min_peaks": 2, "max_abs_ppm": 20, "high_res_only": True})
    assert result["gradient_metric_keys"] == ["A"]
    assert result["selection_metric_keys"] == ["A", "C"]
    assert result["supervised_metric_keys"] == ["A", "C"]
    assert result["counts"]["eligible_acquisitions"] == 3
    assert result["counts"]["training_acquisitions"] == 1
    assert result["counts"]["gradient_selection_overlap"] == 1


def test_bad_spectrum_position_cannot_wrap_from_end():
    meta, structures = population()
    with pytest.raises(ValueError, match="positional acquisition"):
        supervision(meta, structures, np.zeros(7), np.array([]), np.array([-1]),
                    pl.DataFrame({"metric_key": ["A"]}), {})


def test_molecular_indices_must_match_array_ownership():
    meta, structures = population()
    with pytest.raises(ValueError, match="positional molecule"):
        supervision(meta, structures.reverse(), np.zeros(7), np.array([]), np.array([], dtype=int),
                    pl.DataFrame({"metric_key": ["A"]}), {})


def test_verification_rejects_same_byte_replacement(tmp_path):
    path = tmp_path / "input"
    path.write_bytes(b"original")
    bindings, stamps = {"input": digest(path)}, {"input": stamp(path)}
    verify(tmp_path, bindings, stamps)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"original")
    replacement.replace(path)
    with pytest.raises(ValueError, match="input changed"):
        verify(tmp_path, bindings, stamps)


def test_source_mutation_cannot_publish_completion(tmp_path):
    source, out = tmp_path / "source", tmp_path / "complete.json"
    source.write_bytes(b"original")
    bindings, stamps = {"source": digest(source)}, {"source": stamp(source)}
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input changed"):
        publish(out, {"status": "complete"}, lambda: verify(tmp_path, bindings, stamps))
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source"]


def test_completed_publication_cannot_be_replaced(tmp_path):
    out = tmp_path / "complete.json"
    publish(out, {"value": 1}, lambda: None)
    with pytest.raises(FileExistsError):
        publish(out, {"value": 2}, lambda: None)
    assert json.loads(out.read_text()) == {"value": 1}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["complete.json"]


def test_metric_cache_requires_complete_exact_spelling_and_query_ownership():
    structures = pl.DataFrame({"mol_id": [0, 1], "smiles": ["CCO", "CCCO"],
                               "key": ["A", "B"], "formula": ["C2H6O", "C3H8O"]})
    cache = structures.with_columns(pl.col("key").alias("metric_key"))
    queries = structures.head(1)
    selection = cache.tail(1)
    verify_metric_universe(structures, cache, queries, selection)
    with pytest.raises(ValueError, match="full-corpus metric"):
        verify_metric_universe(structures, cache.head(1), queries, selection)
    with pytest.raises(ValueError, match="full-corpus metric"):
        verify_metric_universe(structures, cache.with_columns(pl.lit("wrong").alias("metric_key")),
                               queries, selection)
    # Even a metric-equivalent alternate spelling needs its own audited binding.
    with pytest.raises(ValueError, match="spelling lacks exact"):
        verify_metric_universe(structures, cache, queries.with_columns(pl.lit("OCC").alias("smiles")),
                               selection)
    with pytest.raises(ValueError, match="spelling lacks exact"):
        verify_metric_universe(structures, cache, queries,
                               selection.with_columns(pl.lit(9).alias("mol_id")))
