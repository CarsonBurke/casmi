import numpy as np
import polars as pl

from scripts.denovo.crossed_bags_score import mapped_member, probability
from scripts.denovo.crossed_bags_sensitivity import summarize
from scripts.denovo.value_branches import first_branch


def test_mapped_npz_members_have_native_offsets(tmp_path):
    out = tmp_path / "native.npz"
    keys = np.arange(11, dtype=np.int64)
    scores = np.linspace(-2, 0, 11, dtype=np.float32)
    np.savez(out, row=keys, ll=scores)
    assert np.array_equal(mapped_member(out, "row"), keys)
    assert np.array_equal(mapped_member(out, "ll"), scores)


def test_drawing_offset_cancels_in_margin_but_changes_win_transition():
    rows = pl.DataFrame({
        "qid": pl.Series([7, 7], dtype=pl.UInt32),
        "role": ["truth", "top"],
        "ik14": ["truth", "rival"],
        "f_own": [1., 0.], "f_donor": [-1., 0.],
        "a_own": [1., 0.], "a_donor": [-1., 0.],
        "masked_own": [1., 0.], "masked_donor": [-1., 0.],
        "n_views": [1, 1],
    })
    metadata = pl.DataFrame({"qid": pl.Series([7], dtype=pl.UInt32), "formula": ["C2H6"]})
    assert probability(rows, ("f", "a", "masked"))["interaction_f"] == 1.
    offset = rows.with_columns(
        (pl.col("f_own") + (pl.col("role") == "truth").cast(pl.Float64) * 10).alias("f_own"),
        (pl.col("f_donor") + (pl.col("role") == "truth").cast(pl.Float64) * 10).alias("f_donor"),
        role=pl.when(pl.col("role") == "top").then(pl.lit("random")).otherwise(pl.col("role")),
    )
    assert probability(offset, ("f", "a", "masked"))["interaction_f"] == 0.
    # Include a row from each archived role to exercise the macro helper.
    test = pl.concat([rows, offset.filter(pl.col("role") == "random")])
    assert summarize(test, metadata)["random"]["margin_direction"]["f"]["median_nat"] == 2.


def test_first_branch_uses_shared_prefix_and_distinct_actions():
    assert first_branch([1, 5, 6, 2], [1, 5, 7, 2]) == (2, 6, 7)
    assert first_branch([1, 5, 2], [1, 5, 2]) is None


def test_teacher_labels_require_complete_views_and_cancel_drawing_offsets():
    from scripts.denovo.value_teacher_labels import contrast

    b = pl.DataFrame({"bag_id": ["bag", "bag"], "truth_key": ["truth", "truth"], "rival_key": ["rival", "missing"]})
    physical = pl.DataFrame({
        "bag_id": ["bag"] * 3,
        "metric_key": ["truth", "rival", "missing"],
        "graph_sid": [100, 200, 300],
        "own": [5] * 3, "donor": [6] * 3,
    })
    f = pl.DataFrame({
        "graph_sid": [100, 100, 200, 200, 300],
        "spectrum_row": [5, 6, 5, 6, 5],
        "ll": [-11., -14., -23., -22., -33.],
    })
    labels = contrast(b, physical, f)
    assert labels["delta_f"].to_list() == [4., None]
    assert labels["target"].to_list() == [1., None]


def test_actual_a_prefix_occupancy_counts_the_next_actions_only():
    from scripts.denovo.value_rollouts import occupancy

    paths = np.array([[1, 7, 8, 2], [1, 7, 9, 2], [1, 6, 8, 2]], dtype=np.uint8)
    assert occupancy(paths, bytes([1, 7]), 8, 9) == (2, 1, 1)
