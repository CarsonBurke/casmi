"""Synthetic cases only. Actual archives remain judge-side."""

import numpy as np
import polars as pl
import pytest

from casmi.aligned.pack import key_ids
from scripts.discovery.historical_exposure import (
    alias_groups,
    align,
    crossfold,
    expected_draws,
    prior_locations,
)


def test_ambiguous_alias_keeps_all_claimants():
    a, b, c, d = [k * 14 for k in "ABCD"]
    panel = pl.DataFrame({"key": [a, b], "truth_key": [a, b], "truth_ik14": [a, b]})
    groups = alias_groups(panel, [pl.DataFrame({"a": [a, c, d], "b": [c, d, b]})])
    assert all(groups[x] == [0, 1] for x in (a, b, c, d))
    raw = key_ids(pl.Series([d, c, "E" * 14]))
    normalized = np.array([d, a, c], dtype="S14")
    indices, rows = prior_locations(groups, raw, normalized)
    assert list(zip(indices, rows, strict=True)) == [(i, j) for i in range(2) for j in range(3)]


def test_nominal_owner_alias_and_raw_alias_can_both_identify_single_prior():
    a, b, c = [k * 14 for k in "ABC"]
    raw = key_ids(pl.Series([b, c, a]))
    norm = np.array([a, b], dtype="S14")
    i, r = prior_locations({a: [0], b: [0]}, raw, norm)
    assert i.tolist() == [0, 0, 0] and r.tolist() == [0, 1, 2]


def test_held_sibling_excluded_but_alias_over_fold_counted():
    owners = {"one": [0], "alias": [0], "two": [1]}
    rows = [(["one"], 0, True), (["one", "alias"], 2, True), (["two"], 2, False)]
    context, positive = crossfold([0, 1], owners, rows, np.array([0, 1]))
    assert context.tolist() == [1, 1]
    assert positive.tolist() == [1, 0]


def test_ineligible_query_is_never_silently_omitted():
    panel = pl.DataFrame({"qid": [2, 1]})
    slots = pl.DataFrame({"qid": [1, 2], "draw": [6, 5]})
    assert align(panel, slots, "qid", "draw")["draw"].to_list() == [5, 6]
    with pytest.raises(ValueError, match="missing"):
        align(panel, slots.head(1), "qid", "draw")
    with pytest.raises(pl.exceptions.ComputeError):
        align(panel, pl.concat([slots, slots]), "qid", "draw")


def test_sample_expectation_is_bucket_weighted_without_counting_missing_np():
    exposures = expected_draws(
        np.array([2, 2, 2]),
        np.array([1, 1, 1]),
        np.repeat(np.arange(3), 2),
        np.tile([True, False], 3),
        np.array([0.25, 0.25, 0.50]),
        0.75,
    )
    assert np.isclose(exposures.sum(), 3000 * (192 * 0.25 + 120 * 0.25 + 64 * 0.5))
    np.testing.assert_allclose(exposures[::2] / exposures[1::2], 7)


def test_alias_closure_alternates_stores():
    a, b, c, d = [k * 14 for k in "ABCD"]
    panel = pl.DataFrame({"key": [a], "truth_key": [a], "truth_ik14": [a]})
    raw = np.array([a, d], dtype="S14")
    normalized = np.array([b, c], dtype="S14")
    groups = alias_groups(panel, [pl.DataFrame({"a": [b], "b": [c]})], (raw, normalized))
    assert set(groups) == {a, b, c, d}


def test_shared_family_movement_and_component_reweighting():
    from scripts.discovery.historical_exposure_stats import Paired, touched_families

    groups = np.array([0, 1, 2, 3, 0])
    masked = np.array([False, False, False, True, True])
    scores = np.array(
        [[0, 0.5, 0.5, 0.3], [0, 1, 1, 0.4], [0, 0, 0.7, 0.2], [1, 0, 0.1, 0.5], [1, 0, 0.1, 0.5]]
    )
    grade = Paired(groups, masked, scores, draws=128)
    hit = np.array([True, False, False, False, False])
    touched = touched_families(groups, hit)
    assert touched.tolist() == [True, False, False, False, True]
    assert grade.grade(touched)["mixed"]["contrasts"]["raw"]["difference"] == pytest.approx(0.85 * 0.5 - 0.15)
    assert grade.grade(~masked)["mixed"] is None
    assert grade.grade(touched)["mixed"]["contrasts"]["raw"]["ci"] is None
    gross = grade.contribution(touched)["contrast"]["raw"] + grade.contribution(~touched)["contrast"]["raw"]
    assert gross == pytest.approx(0.85 * 0.5 - 0.15)


def test_arm_fit_reconstruction_uses_original_groups_before_raw_windowing():
    from scripts.discovery.historical_exposure_decision import fit_masks

    d = pl.DataFrame({"qid": [1, 2, 3, 4], "truth_key": ["a"] * 4})
    before = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2, 2, 3, 3, 4, 4],
            "mk": ["a", "b", "a", "b", "c", "a", "b", "b", "c"],
            "formula": ["A", "A", "A", "B", "A", "A", "A", "A", "A"],
            "written": [False, False, True, False, False, False, False, False, False],
            "member": [True, True, False, False, True, True, False, False, True],
        }
    ).with_columns(variant=pl.lit("ship"))
    after = before.with_columns(variant=pl.lit("ship_raw"), mk=pl.lit("a"))
    m = fit_masks(d, pl.concat([after, before]))
    assert m["arm1a"].to_list() == [True, False, True, False]
    assert m["arm1b"].to_list() == [False, True, False, False]
    assert m["arm2"].to_list() == [False, True, True, False]
    with pytest.raises(ValueError, match="missing original"):
        fit_masks(d, after)


def test_no_candidate_answer_does_not_imply_no_training_signal():
    from scripts.discovery.historical_exposure_decision import slot_targets

    bench = pl.DataFrame({"qid": [1, 2, 3], "mol_id": [101, 102, 103], "truth_key": ["a", "b", "c"]})
    panel = bench.with_columns(uid=pl.lit("w1:") + pl.col("mol_id").cast(pl.String)).reverse()
    key = np.array(["a", "b", "other", ""], dtype="S14")
    release = np.array([1.0, np.nan, 0.1, 2.0])
    targets = slot_targets(panel, bench, np.array([0, 1, 3, 4]), release, key)
    assert targets["slot_target_present"].to_list() == [False, False, True]
    assert targets["slot_target_null"].to_list() == [True, True, False]
    assert targets["slot_active"].to_list() == [False, True, True]
    with pytest.raises(ValueError, match="slot row mapping"):
        slot_targets(panel, bench, np.array([0, 3, 2, 4], dtype=np.uint32), release, key)
    with pytest.raises(ValueError, match="bench answers differ"):
        slot_targets(panel, bench.with_columns(truth_key=pl.lit("a")), np.array([0, 1, 3, 4]), release, key)
