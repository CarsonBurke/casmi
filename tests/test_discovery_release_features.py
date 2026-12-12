from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify.decision import load_bundle
from scripts.discovery.release_features import diagnose, drift, layout, limits


@pytest.fixture
def bundle():
    return load_bundle(Path(__file__).resolve().parents[1] / "configs/v13_v8contract_cleanlib_bundle.json")


@pytest.fixture
def slots():
    return pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 3, 4],
            "member": [True, True, False, True, False, False, True],
            "written": [False, False, False, False, True, True, False],
            "ik14": list("ABCDEFG"),
            "release": [-1.0, -2.0, -3.0, -2.0, -1.0, -1.0, -1.0],
            "f0": [1.0, 2.0, 1.0, 3.0, None, 0.0, 0.0],
            "s": [1.0, 0.0, 1.0, 1.0, None, None, 0.0],
            "s2": [1.0, 0.0, 1.0, 1.0, None, None, 0.0],
            "e2e_p_absent": [None, 0.9, None, 0.5, None, None, 0.8],
        }
    )


def test_fallback_is_distinct_from_observed_neutral_and_structural_absence(bundle, slots):
    arm = bundle.arm2_cross_channel
    m = np.array([np.nan, np.nan, 2.0, np.nan, 1.0, 1.0, np.nan])
    scores = slots["release"].to_numpy()
    saved, _ = arm.score(slots, scores, m)
    args = np.arange(1, 6), slots, scores, m, arm
    summary, both, x, paths, observed = diagnose(*args, saved)
    assert summary["only_hypothesis"] == summary["only_member"] == summary["empty"] == 1
    assert summary["missing_leader_other_member_covered"] == 1
    assert summary["coverage"]["member_leader"]["finite"]["e2e_p_absent"] == 1
    assert summary["coverage"]["member"]["finite"]["e2e_p_absent"] == 3
    np.testing.assert_array_equal(both, [True, True, False, False, False])
    np.testing.assert_array_equal(paths["write"], [False, True])
    np.testing.assert_allclose(x[:, 3], 0)
    np.testing.assert_array_equal(observed[:, 3], [False, True])
    details = summary["paths"]["both"]["features"]
    for term in ("e2e_p_absent_c", "f0_hm_gap"):
        assert details[term]["fallback"]["n"] == details[term]["observed_zero"] == 1
    assert details["s2_m1_margin_z"]["fallback"]["n"] == 1
    assert summary["paths"]["write"]["features"]["f0_hm_gap"]["observed"] == {"n": 0}
    with pytest.raises(ValueError, match="unreconciled"):
        diagnose(*args, saved + 0.001)


def test_conditional_bounds_include_ties_and_exclude_definite_losers(bundle):
    arm = replace(bundle.arm1_within_formula, hyp_f0_extra=0.0, hyp_f0_rank_extra=0.0)
    sf = slotfill.Weights("test", ("is_write",), (0.0,), (), (), (), 0.1, {})
    slots = pl.DataFrame(
        {
            "qid": [2] * 3,
            "member": [True, False, False],
            "written": [False, False, True],
            "release": [-2.0, -1.0, -4.0],
        }
    )
    slots = slots.with_columns(
        [pl.lit(None, dtype=t).alias(c) for c, t in slotfill.RAW.items() if c not in slots.columns]
    )
    ids = np.arange(3)
    note, both, lo, hi = limits(ids, slots, arm, sf)
    np.testing.assert_array_equal(both, [False, False, True])
    np.testing.assert_allclose(lo, [[0, -np.log(2.0), 0]])
    np.testing.assert_allclose(hi, [[1, np.log(2.0), 3.5 * abs(arm.hyp_phys_weight) / 3]])
    assert note["possible_winners"]["mean"] == 2
    note, _, lo, hi = limits(ids, slots, arm, replace(sf, coef=(1.0,)))
    assert note["possible_winners"]["mean"] == 1
    np.testing.assert_array_equal(hi, lo)
    np.testing.assert_allclose(hi, [[0, -np.log(2.0), 1 / 3]])
    with pytest.raises(ValueError, match="unbounded"):
        limits(ids, slots, replace(arm, score_written_hyp_phys=True), sf)


def test_layout_compares_the_same_observed_slot_window_and_requires_owners(slots):
    slots = slots.with_columns(release=pl.Series([-1.0, -2.0, -501.0, -500.0, -1.0, -1.0, -1.0]))
    note, values = layout(np.arange(1, 6), slots)
    assert note["both_through_500"] == note["hypothesis_first"] == note["empty"] == 1
    np.testing.assert_array_equal(values, [3.0])
    assert drift(values, np.array([])) is None
    assert drift(values, -values)["delta"] == -6.0
    for ids in ([1, 2, 3], [1, 2, 2, 3, 4]):
        with pytest.raises(ValueError, match="foreign"):
            layout(np.array(ids), slots)


def test_cdf_bounds_bracket_partial_identification_including_ties():
    ref = np.array([0.0, 0.0, 1.0, 1.0])
    lo = np.array([0.0, 1.0, 1.0, 1.0])
    hi = np.ones(4)
    note = drift(ref, lo, hi)
    assert note["delta_bounds"] == note["ks_bounds"] == [0.25, 0.5]
    assert drift(ref, lo, lo)["ks_bounds"] == [0.25, 0.25]
    assert drift(ref, np.zeros(4), hi)["ks_bounds"] == [0.0, 0.5]
    with pytest.raises(ValueError, match="inverted"):
        drift(ref, hi, lo)
