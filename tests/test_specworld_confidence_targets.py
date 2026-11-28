import numpy as np
import polars as pl
import pytest

from casmi.specworld import confidence_targets as targets


def _fixtures():
    candidates = pl.DataFrame({
        "qid": [5, 7, 5, 5],
        "slot": [2, 0, 1, 0],
        "ik14": ["b", "d", "c", "a"],
        "key": ["different", "truth-7", "truth-5", "another"],
        "smiles": ["B", "D", "C", "A"],
        "is_true": [False, True, True, False],
        "from_db": [False, True, True, True],
    })
    truths = pl.DataFrame({
        "qid": [7, 5], "truth_key": ["truth-7", "truth-5"], "truth_smiles": ["D", "T"],
    })
    rows = pl.DataFrame({"smiles": ["T", "A", "B", "C", "D"], "row": [4, 2, 0, 3, 1]})
    fps = np.zeros((5, 32), dtype=np.uint64)
    fps[:, 0] = [0b0011, 0b0100, 0b1000, 0b0111, 0b0011]
    return candidates, truths, rows, fps


def test_targets_keep_exactness_separate_and_preserve_slot_order():
    candidates, truths, rows, fps = _fixtures()
    actual = targets.build_confidence_targets(candidates, truths, rows, fps)
    assert actual.columns == list(targets.TARGET_COLUMNS)
    assert actual.select(*targets.SLOT_ID, "is_true", "from_db").equals(candidates.select(*targets.SLOT_ID, "is_true", "from_db"))
    np.testing.assert_allclose(actual["tanimoto"], [1., 1., 2 / 3, 0.])
    np.testing.assert_allclose(actual["morgan_centrality"], [1 / 3, 0., 1 / 3, 0.])
    np.testing.assert_array_equal(actual["morgan_centrality_deleted"], 0.)
    assert actual.schema["tanimoto"] == pl.Float32


def test_deleted_centrality_excludes_all_exact_db_roles_and_keeps_generated_truth(monkeypatch):
    candidates, truths, rows, fps = _fixtures()
    original = candidates.filter(pl.col("qid") == 5)
    same_truth = original.filter(pl.col("is_true"))
    candidates = pl.concat((
        original,
        same_truth.with_columns(slot=pl.lit(3, dtype=pl.Int64), ik14=pl.lit("copy")),
        same_truth.with_columns(slot=pl.lit(4, dtype=pl.Int64), ik14=pl.lit("gen"), from_db=pl.lit(False)),
    ))
    # Tiny block bound must keep the candidate graph together.
    monkeypatch.setattr(targets, "_BLOCK_ROWS", 2)
    actual = targets.build_confidence_targets(candidates, truths, rows, fps)
    np.testing.assert_allclose(actual["morgan_centrality_deleted"], [1 / 3, 0., 0., 0., 1 / 3])
    np.testing.assert_array_equal(actual["is_true"], [False, True, False, True, True])



@pytest.mark.parametrize("kind", ["slot", "truth", "exact", "missing", "empty", "bounds"])
def test_unknown_or_inconsistent_bindings_are_rejected(kind):
    candidates, truths, rows, fps = _fixtures()
    if kind == "slot":
        candidates = pl.concat((candidates, candidates.head(1)))
    elif kind == "truth":
        truths = truths.filter(pl.col("qid") != 7)
    elif kind == "exact":
        candidates = candidates.with_columns(~pl.col("is_true"))
    elif kind == "missing":
        rows = rows.filter(pl.col("smiles") != "C")
    elif kind == "empty":
        fps[3] = 0
    else:
        rows = rows.with_columns(pl.col("row") + 10)
    with pytest.raises(ValueError):
        targets.build_confidence_targets(candidates, truths, rows, fps)


def test_shared_cache_reader_uses_only_existing_exact_drawings(monkeypatch):
    candidates, truths, rows, fps = _fixtures()
    expanded = np.unpackbits(fps.view(np.uint8), axis=1)
    row, indices = np.nonzero(expanded)
    offsets = np.r_[0, np.cumsum(np.bincount(row, minlength=len(fps)))]

    class ReadOnly:
        def found(self, keys):
            assert set(keys) == {"A", "B", "C", "D", "T"}
            return rows.filter(pl.col("smiles").is_in(keys.implode()))

        def arrays(self):
            return indices.astype(np.uint16), None, offsets

    monkeypatch.setattr(targets, "morgan_cache", ReadOnly)
    actual = targets.cached_confidence_targets(candidates, truths)
    assert actual.equals(targets.build_confidence_targets(candidates, truths, rows, fps))


def test_new_rollout_drawings_can_prepare_the_shared_cache_once(monkeypatch):
    candidates, truths, rows, fps = _fixtures()
    expanded = np.unpackbits(fps.view(np.uint8), axis=1)
    row, indices = np.nonzero(expanded)
    offsets = np.r_[0, np.cumsum(np.bincount(row, minlength=len(fps)))]
    calls = []

    class Shared:
        def rows(self, keys, workers):
            assert keys.n_unique() == len(keys)
            assert workers == 2
            calls.append(keys.to_list())
            lookup = dict(rows.iter_rows())
            return np.array([lookup[key] for key in keys], dtype=np.int64)

        def arrays(self):
            return indices.astype(np.uint16), None, offsets

    monkeypatch.setattr(targets, "morgan_cache", Shared)
    monkeypatch.setattr(targets.compile_cache, "grant", lambda: 2)
    actual = targets.cached_confidence_targets(candidates, truths, prepare_missing=True)
    assert actual.equals(targets.build_confidence_targets(candidates, truths, rows, fps))
    assert len(calls) == 1
    assert set(calls[0]) == {"A", "B", "C", "D", "T"}
