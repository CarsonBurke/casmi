import numpy as np
import polars as pl
import pytest
from casmi import receipt
from scripts.bench.refit_catalogue_inverse import FEATURES, compare_scores, plan_parts, require_canary, top_rows, verify_rows
from scripts.bench.refit_catalogue_run import groups
from scripts.bench.refit_inverse_scores import block_bounds
from scripts.bench.refit_window_sample import draw


def test_split_preserves_physical_rows_and_complete_bags():
    queries = pl.DataFrame({
        "pop": ["enveda", "enveda", "np"],
        "qid": [45, 46, 47],
        "f_start": [60, 150, 200],
        "f_reps": [3, 2, 1],
        "spectra": [[1, 2, 3], [4, 5], [6, 7]],
    })
    parts = plan_parts(queries, maximum=8, first_limit=5)
    assert [p["pairs"] for p in parts] == [3, 3, 7, 2]
    assert [p["start"] for p in parts] == [0, 1, 2, 5]
    assert [p["spans"] for p in parts] == [
        [[45, 60, 61]], [[45, 61, 62]], [[45, 62, 63], [46, 150, 152]], [[47, 200, 201]],
    ]
    scores = pl.DataFrame({"qid": [45, 46, 46], "isomer_row": [62, 150, 151]})
    verify_rows(scores, parts[2])
    with pytest.raises(ValueError, match="changed physical order"):
        verify_rows(scores.reverse(), parts[2])
    assert block_bounds(np.array([3, 3, 3, 2, 2]), max_candidates=4, max_pairs=5) == [
        (0, 1), (1, 2), (2, 4), (4, 5),
    ]


def test_top64_has_stable_physical_ties_and_merges_split_candidates():
    a = pl.DataFrame({"qid": [4] * 64, "isomer_row": list(range(10, 74)), "joint_mean": [1.] * 64})
    b = pl.DataFrame({"qid": [4, 4, 4], "isomer_row": [2, 1, 0], "joint_mean": [1., float("nan"), 2.]})
    found = top_rows(pl.concat([top_rows(a.reverse()), top_rows(b)]))
    assert found["isomer_row"].to_list() == [0, 2, *range(10, 72)]


def test_canary_pins_weights_and_rejects_a_changed_rival_order(tmp_path):
    path = tmp_path / "manifest.json"
    checkpoint, runtime, plan = {"sha256": "checkpoint"}, {"sha256": "runtime"}, {"sha256": "plan"}
    exact = {"means_match": True, "maxima_exact": True, "support_equal": True, "each_query_supported": True,
             "top64_equal": True}
    gate = {"checkpoint": checkpoint, "runtime": runtime, "plan": plan, "comparisons": {"traced": exact, "warm-repeat": exact}}
    receipt.write(path, gate)
    assert require_canary(path, checkpoint, runtime, plan) == receipt.file_digest(path)
    with pytest.raises(ValueError, match="matched production canary"):
        require_canary(path, {"sha256": "other"}, runtime, plan)
    gate["comparisons"]["warm-repeat"] = exact | {"top64_equal": False}
    receipt.write(path, gate)
    with pytest.raises(ValueError, match="matched production canary"):
        require_canary(path, checkpoint, runtime, plan)


def test_lease_groups_keep_arms_and_cell_limits():
    parts = [{"pop": "enveda", "pairs": p} for p in (2, 6, 3)]
    parts.extend({"pop": "np", "pairs": p} for p in (1, 7))
    assert groups(parts, maximum=8) == [[0, 1], [2], [3, 4]]
    with pytest.raises(ValueError, match="exceeds"):
        groups(parts, maximum=5)


def test_mean_tolerance_preserves_exact_maxima_and_top64():
    reference = pl.DataFrame({"qid": [4, 4], "isomer_row": [0, 1], **{name: [1.0, 10.0] for name in FEATURES}})
    stable = reference.with_columns(pl.col("joint_mean") + 7.6e-6)
    result = compare_scores(stable, reference)
    assert result["means_match"] and result["maxima_exact"] and result["top64_equal"]
    assert result["changed_cells"] == 2
    wrong = stable.with_columns(pl.col("xe_max") + 1e-8)
    assert not compare_scores(wrong, reference)["maxima_exact"]


def test_off_formula_sample_counts_only_window_representatives():
    reps = np.array([5, 20, 20])
    offsets = np.array([0, 5, 25, 45])
    first = np.array([100, 200, 400, 500])
    count, rows = draw(0, 3, 1, 77, offsets, reps, first)
    assert count == 25 and len(rows) == len(np.unique(rows)) == 3
    assert np.isin(rows, np.r_[100:105, 400:420]).all()
    assert np.array_equal(rows, draw(0, 3, 1, 77, offsets, reps, first)[1])
    assert draw(0, 1, 1, 77, offsets, reps, first)[0] == 5
    assert draw(1, 2, 1, 77, offsets, reps, first)[0] == 0
