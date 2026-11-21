import polars as pl

from casmi.prior2.evaluation import frozen_rival_pairs, one_drawing_per_key


def test_reference_rival_uses_independent_metric_key_maxima():
    frame = pl.DataFrame({
        "qid": [0] * 5,
        "ordinal": list(range(5)),
        "metric_key": ["truth", "ref", "ref", "different", None],
        "is_true": [True, False, False, False, False],
        "guarded_inverse": [1., 4., 2., 3., 9.],
        "plant": [2., 1., 6., 3., 5.],
        "measurement": [0., 3., 1., 4., 2.],
        "pc_n_cids": [1, None, 2, 0, None],
    })
    stats = frozen_rival_pairs(frame, pl.DataFrame({"qid": [0]}), pl.Series(["ref"]),
                               ["plant", "measurement"])
    assert stats["referenced"].item()
    assert stats["plant_rival"].item() == 6.0
    assert stats["measurement_rival"].item() == 3.0
    chosen = one_drawing_per_key(frame)
    assert chosen["ordinal"].to_list() == [0, 2, 3, 4]


def test_legacy_scope_keeps_roster_and_truth_misses():
    from scripts.prior2.legacy_read import describe_scores

    rows = pl.DataFrame({
        "qid": pl.Series([0, 1], dtype=pl.UInt32),
        "ordinal": [0, 1],
        "ik14": ["candidate-a", "candidate-b"],
        "metric_key": ["a", "b"],
        "is_true": [True, False],
        "np": [False, False],
        "known": [True, True],
        "popularity": [2., 0.],
        "plant": [float("nan"), 1.],
        "measurement": [4., 1.],
        "pc_n_cids": [1, None],
    })
    qids = pl.Series("qid", [0, 1, 2], dtype=pl.UInt32)
    panel = qids.to_frame()
    context = panel.with_columns(
        catalogue_annotation=pl.Series([False, True, True]),
        catalogue_obscurity=pl.Series([1, 0, 0], dtype=pl.UInt8),
    )
    evaluated = describe_scores(rows, panel, pl.Series([], dtype=pl.String), context, canonical=True)
    for results, _ in evaluated.values():
        assert results["measurement"].to_list() == [1., 0., 0.]
        assert results["plant"].to_list() == [0., 0., 0.]
        assert results["rows"].to_list() == [1, 1, 0]
        assert results["truth_drawings"].to_list() == [1, 0, 0]
        assert results["plant_scored"].to_list() == [False, False, False]
        assert results["annotated"].to_list() == [False, True, True]


def test_numeric_projection_uses_catalogue_rows_and_fallback_ordinals():
    import numpy as np
    from scripts.prior2.legacy_read import attach_scores

    frame = pl.DataFrame({
        "ordinal": [10, 20, 30, 40],
        "catalogue_row": [3, None, 1, None],
        "smiles": ["A", "B", "C", None],
        "formula": ["CH"] * 4,
        "db_member": [True, False, True, False],
    })
    catalogue = np.array([1, 3]), np.array([[11., 12.], [31., 32.]])
    sparse = np.array([20]), np.array([[21., 22.]])
    result = attach_scores(frame, catalogue, sparse)
    np.testing.assert_array_equal(result["plant"].to_numpy(), [31., 21., 11., np.nan])
    np.testing.assert_array_equal(result["measurement"].to_numpy(), [32., 22., 12., np.nan])
