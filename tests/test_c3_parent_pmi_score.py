from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi.aligned.score import BUCKETS, ScoreShape
from casmi.aligned.writer import WriterConfig, evidence_fields
from casmi.inverse.annotate import formula_counts
from scripts.editsearch.c3_parent_pmi_score import (
    RANK_SCHEMA,
    _held_encoder,
    _native_batches,
    pair_candidates,
    rank_top,
)


def test_candidate_pairs_preserve_panel_identity_empty_bags_and_withhold_own_key():
    queries = pl.DataFrame({
        "panel": ["fit", "fit", "clean_z", "clean_z"],
        "qid": [9, 10, 9, 15],
        "formula": ["CH4", "CH4", "CH4", "C"],
        "own_key": ["A", "B", None, None],
        "readable": [True, False, True, True],
    })
    catalogue = pl.DataFrame({
        "formula": ["CH4", "CH4", "CH4", "H2O"], "metric_key": ["A", "B", "C", "D"],
        "smiles": ["C", "C", "C", "O"], "isomer_row": [7, 4, 2, 9],
    })
    pairs, bounds = pair_candidates(queries, catalogue)
    np.testing.assert_array_equal(pairs, [1, 2, 0, 1, 2])
    np.testing.assert_array_equal(bounds, [0, 2, 2, 5, 5])
    rank = rank_top(queries, catalogue, bounds, pairs, np.array([1., 1., 4., 5., np.nan]))
    assert rank.schema == pl.Schema(RANK_SCHEMA)
    assert rank.select("panel", "qid", "slot", "isomer_row").rows() == [
        ("clean_z", 9, 0, 4), ("clean_z", 9, 1, 7), ("fit", 9, 0, 2), ("fit", 9, 1, 4),
    ]


def test_native_batches_bind_exact_tokens_formulas_and_held_evidence():
    config = replace(WriterConfig(lossless=True), spectra=1, peaks=2)
    formulas = formula_counts(["CH4", "H2O"])
    _, source = ScoreShape(BUCKETS[0], config).empty(config.pad)
    arrays = {name: source[name][:2].copy() for name in evidence_fields(config)}
    arrays["p_mz"][:, 0] = [12.0, 16.0]
    arrays["p_slot"][:, 0] = 0
    arrays["p_w"][:, 0] = 0.8
    arrays["p_sw"][:, 0, 0] = [0.7, 0.6]
    off = np.array([0, 3, 63])
    tok = np.arange(1, 64, dtype=np.uint8)
    candidate = np.array([0, 1, 1], dtype=np.uint32)
    bounds = np.array([0, 2, 3])
    seen = []
    for bucket, wire, records in _native_batches(config, formulas, arrays, bounds, candidate, off, tok):
        rows = ScoreShape(BUCKETS[bucket], config).views(wire.numpy())
        for i, record in enumerate(records):
            slot = rows["owner"][i]
            q = np.searchsorted(bounds, record, side="right") - 1
            c = candidate[record]
            np.testing.assert_array_equal(rows["tokens"][i, :off[c + 1] - off[c]], tok[off[c]:off[c + 1]])
            np.testing.assert_array_equal(rows["formula"][slot], formulas[q])
            assert rows["p_mz"][slot, 0] == arrays["p_mz"][q, 0]
            assert rows["p_sw"][slot, 0, 0] == arrays["p_sw"][q, 0, 0]
            seen.append(record)
    assert seen == [0, 1, 2]



def test_held_context_requires_ordered_physical_scans_and_measured_source(tmp_path):
    config = replace(WriterConfig(lossless=True), spectra=2, peaks=2)
    _, source = ScoreShape(BUCKETS[0], config).empty(config.pad)
    queries = pl.DataFrame({"qid": [8], "spectra": [[12, 17]]})
    formula = formula_counts(["CH4"])
    arrays = {name: source[name][:1] for name in evidence_fields(config)}
    path = tmp_path / "context.npz"
    np.savez(path, qids=[8], formula=formula, spectra=np.array([[12, 17]]), **arrays)
    valid, _ = _held_encoder(path, queries, config, formula)
    assert valid.tolist() == [True]
    np.savez(path, qids=[8], formula=formula, spectra=np.array([[17, 12]]), **arrays)
    with pytest.raises(ValueError, match="acquisition order"):
        _held_encoder(path, queries, config, formula)
    arrays["source"][:] = 1
    np.savez(path, qids=[8], formula=formula, spectra=np.array([[12, 17]]), **arrays)
    with pytest.raises(ValueError, match="measured-only"):
        _held_encoder(path, queries, config, formula)
