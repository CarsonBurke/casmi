"""Data/identity/indexing semantics only; no neural model executes on CPU."""

import hashlib
import json

import numpy as np
import polars as pl
import pytest

from casmi.studies.chimera_readout import (
    baseline_checkpoint,
    combine_layout,
    global_folds,
    require_gpu,
    splice_readouts,
    table_arrays,
    verify_expansion,
)


def tables():
    old = pl.DataFrame({"qid": [0, 0, 1, 1], "ik14": ["a", "b", "c", "d"],
                        "fwd_ll": [1., None, 2., 3.], "fwd_readout": [11., None, 22., 33.]}).cast({
                            "qid": pl.UInt32, "fwd_readout": pl.Float32})
    new = pl.DataFrame({"qid": [0], "ik14": ["x"], "fwd_ll": [4.], "fwd_readout": [None]}).cast(old.schema)
    expanded = pl.concat([old, new]).sort("qid", "ik14")
    layout = pl.DataFrame({"qid": [0, 0, 1, 1, 0], "ik14": ["a", "b", "c", "d", "extra"],
                           "peak_off": [0, None, 4, 6, 8], "n_peaks": [2, None, 2, 2, 2]}).cast({"qid": pl.UInt32})
    new_layout = pl.DataFrame({"qid": [0], "ik14": ["x"], "peak_off": [0], "n_peaks": [2]}).cast({"qid": pl.UInt32})
    queries = pl.DataFrame({"qid": [0, 1], "peak_off": [0, 2], "n_peaks": [2, 2]})
    return old, new, expanded, layout, new_layout, queries


def test_global_fold_mapping_precedes_any_c3_subset():
    qids = pl.Series("qid", [0, 5, 9, 11, 13], dtype=pl.UInt32)
    folds = np.random.default_rng(0).permutation(len(qids)) % 5
    mapping = pl.DataFrame({"qid": qids, "fold": folds})
    actual = global_folds(qids, mapping)
    assert actual == dict(zip(qids, folds, strict=True))
    with pytest.raises(ValueError, match="query IDs"):
        global_folds(qids[:2], mapping)
    with pytest.raises(ValueError, match="producer"):
        global_folds(qids, mapping.with_columns((pl.col("fold") + 1) % 5))


def test_density_offsets_use_exact_lists_excluding_cache_union_extras():
    old, new, expanded, old_layout, new_layout, queries = tables()
    layout = combine_layout(old, new, old_layout, new_layout, 10)
    assert layout.height == 5
    assert "extra" not in layout["ik14"]
    assert layout.filter(pl.col("ik14") == "x")["peak_off"].item() == 10
    ordered, arrays = table_arrays(expanded, layout, queries, np.array([0, 1]), 3, 2)
    assert ordered["ik14"].to_list() == ["a", "b", "x", "c", "d"]
    np.testing.assert_array_equal(arrays["valid"], [[True, False, True], [True, True, False], [False] * 3])
    np.testing.assert_array_equal(arrays["off"][0], [0, 0, 10])
    np.testing.assert_array_equal(arrays["ll"][0], [1., 0., 4.])
    np.testing.assert_array_equal(arrays["npk"], [2, 2, 0])


def test_missing_or_misaligned_supported_density_is_never_silently_filled():
    old, new, expanded, old_layout, new_layout, queries = tables()
    for bad in (new_layout.head(0), new_layout.with_columns(pl.lit(3).alias("n_peaks")),
                new_layout.with_columns(pl.lit(None, dtype=pl.Int64).alias("n_peaks"))):
        layout = combine_layout(old, new, old_layout, bad, 10)
        with pytest.raises(ValueError, match="lacks matching"):
            table_arrays(expanded, layout, queries, np.array([0, 1]), 3, 3)
    layout = combine_layout(old, new, old_layout, new_layout, 10)
    bad_ll = expanded.with_columns(pl.when(pl.col("ik14") == "x").then(float("inf"))
                                   .otherwise(pl.col("fwd_ll")).alias("fwd_ll"))
    with pytest.raises(ValueError, match="nonfinite"):
        table_arrays(bad_ll, layout, queries, np.array([0, 1]), 3, 2)
    with pytest.raises(ValueError, match="negative"):
        combine_layout(old, new, old_layout, new_layout.with_columns(pl.lit(-1).alias("peak_off")), 10)


def test_old_nulls_and_non_c3_scores_are_preserved_in_complete_keyed_outputs():
    old, _, expanded, *_ = tables()
    control = pl.DataFrame({"qid": [0, 0], "ik14": ["a", "b"], "fwd_readout": [12., None]}).cast({"qid": pl.UInt32})
    treatment = pl.DataFrame({"qid": [0, 0, 0], "ik14": ["a", "b", "x"],
                              "fwd_readout": [13., None, 44.]}).cast({"qid": pl.UInt32})
    left, right = splice_readouts(old, expanded, pl.Series([0], dtype=pl.UInt32), control, treatment)
    assert left.height == old.height and right.height == expanded.height
    assert left["fwd_readout"].dtype == right["fwd_readout"].dtype == pl.Float32
    assert left.filter(pl.col("qid") == 1)["fwd_readout"].to_list() == [22., 33.]
    assert right.filter(pl.col("qid") == 1)["fwd_readout"].to_list() == [22., 33.]
    assert left.filter(pl.col("ik14") == "b")["fwd_readout"].item() is None
    bad = control.with_columns(pl.col("fwd_readout").fill_null(0.))
    with pytest.raises(ValueError, match="null mask"):
        splice_readouts(old, expanded, pl.Series([0], dtype=pl.UInt32), bad, treatment)
    with pytest.raises(ValueError, match="incomplete"):
        splice_readouts(old, expanded, pl.Series([0], dtype=pl.UInt32), control.head(1), treatment)


def test_gpu_admission_has_no_neural_cpu_fallback(monkeypatch):
    import casmi.studies.chimera_readout as module

    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="native CUDA BF16"):
        require_gpu()
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module.torch.cuda, "is_bf16_supported", lambda **_: False)
    with pytest.raises(RuntimeError, match="native CUDA BF16"):
        require_gpu()


def test_expansion_preserves_original_evidence_and_only_appends_c3():
    old, _, expanded, *_ = tables()
    c3 = pl.Series([0], dtype=pl.UInt32)
    assert verify_expansion(old, expanded, c3).height == 1
    with pytest.raises(ValueError, match="dropped"):
        verify_expansion(old, expanded.filter(pl.col("ik14") != "d"), c3)
    with pytest.raises(ValueError, match="changed original"):
        verify_expansion(old, expanded.with_columns(pl.col("fwd_ll") + 1), c3)
    with pytest.raises(ValueError, match="outside"):
        verify_expansion(old, expanded, pl.Series([1], dtype=pl.UInt32))


def test_density_checkpoint_must_match_archived_baseline_family(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"baseline weights")
    expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"inputs": {"forward_v2": {"sha256": expected}}}))
    assert baseline_checkpoint(checkpoint, manifest) == expected
    checkpoint.write_bytes(b"different model")
    with pytest.raises(ValueError, match="archived baseline"):
        baseline_checkpoint(checkpoint, manifest)
