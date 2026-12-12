import json

import numpy as np
import pytest

from scripts.v35.retrieved_grade import ARMS, grade


def readers(x, z):
    return {k: (np.array(x, dtype=float), np.array(z, dtype=float)) for k in ARMS}


def test_empty_and_unreached_owners_stay_in_denominator_and_filter_cost_is_visible():
    # Two empties, a retrieved tie, and one nonempty slate with a missing answer.
    result = grade(
        [0, 0, 2, 3, 3],
        [-1, 0, -1, -1],
        [0, 1, 2, 3],
        readers([0, 0, 99], [np.inf, 0, 0, -3]),
        full_width=[0, 2, 2, 1],
        full_present=[False, True, True, False],
        masks={"none": np.zeros(4, bool)},
    )
    s = result["scores"]["full"]
    assert s["rr25"] == pytest.approx(0.75 / 4)
    assert s["top1"] == 0.125 and s["top25"] == 0.25
    assert s["outside_brier"] == 0.125
    assert s["outside_nll"] == pytest.approx(np.log(2) / 2)
    assert s["conditional_nll"] == pytest.approx(np.log(2))
    assert s["joint_nll"] == pytest.approx(0.75 * np.log(2))
    assert s["calibration"]["prevalence"] == s["calibration"]["mean_prediction"] == 0.75
    assert s["calibration"]["ece10"] == 0.0
    assert result["support"]["owners"] == 4 and result["support"]["empty"] == 2
    assert result["prefilter"] == dict(slots=5, empty=1, present=2, missing=2, lost_targets=1)
    assert result["slices"]["complete"]["support"]["present"] == 1
    assert result["slices"]["filtered"]["support"]["missing"] == 2
    assert result["slices"]["filtered"]["scores"]["full"]["conditional_nll"] is None
    assert result["slices"]["nonempty"]["scores"]["full"]["outside_brier"] == 0.25
    assert result["slices"]["none"]["scores"]["full"]["rr25"] is None
    assert result["contrasts"]["full - source"]["joint_nll"]["ci95"] is None
    json.dumps(result, allow_nan=False)


def test_tie_straddles_cutoff_at_original_logit_scale():
    # Only position 25 in the three-way tie pays, under the canonical 1e-5 relative tolerance.
    x = np.r_[np.full(24, 200.0), 100.0, 100.0005, 99.9995]
    result = grade([0, 27], [24], [1], readers(x, [-1.0]))
    s = result["scores"]["source"]
    assert s["top1"] == 0.0 and s["top25"] == pytest.approx(1 / 3)
    assert s["rr25"] == pytest.approx(1 / 75)


def test_all_empty_lists_are_known_outside_with_no_conditional_loss():
    result = grade([0, 0, 0], [-1, -1], [0, 1], readers([], [-50.0, 50.0]))
    row = result["scores"]["full"]
    assert row["joint_nll"] == row["outside_brier"] == row["rr25"] == 0.0
    assert row["conditional_nll"] is None
    assert result["prefilter"] is None
    assert result["contrasts"]["full - source"]["conditional_nll"] == dict(delta=None, ci95=None)
    json.dumps(result, allow_nan=False)


def test_extreme_logits_do_not_clip_or_overflow():
    s = grade([0, 2, 3], [0, -1], [0, 1], readers([-1000.0, 1000.0, 0.0], [1000.0, -1000.0]))["scores"][
        "full"
    ]
    assert s["outside_nll"] == 1000.0 and s["outside_brier"] == 1.0
    assert s["conditional_nll"] == s["joint_nll"] == 2000.0


def test_paired_component_bootstrap_preserves_large_components_and_hit_denominators():
    # One large component with 11 misses and 9 gains, 20 singleton losses.
    ids = np.r_[np.zeros(20, int), np.arange(1, 21)]
    target = np.r_[np.full(11, -1), np.zeros(29, int)]
    arms = readers(np.tile([0.0, 1.0], len(ids)), np.zeros(len(ids)))
    better = np.where(ids == 0, 1.0, -1.0)
    arms["full"] = (np.column_stack([better, -better]).ravel(), arms["source"][1])
    arms["source"] = (np.column_stack([-better, better]).ravel(), arms["source"][1])
    arms["tied_within"] = (np.zeros(80), np.zeros(40))
    result = grade(np.arange(0, 81, 2), target, ids, arms, draws=257)
    rng = np.random.default_rng(20261211)
    picks = rng.integers(21, size=(257, 21))
    large = (picks == 0).sum(1)
    other = 21 - large
    diff = 9 * large - other
    rr = diff * 0.5 / (20 * large + other)
    conditional = -2.0 * diff / (9 * large + other)
    rows = result["contrasts"]["full - source"]
    np.testing.assert_allclose(rows["rr25"]["ci95"], np.quantile(rr, [0.025, 0.975]))
    np.testing.assert_allclose(rows["conditional_nll"]["ci95"], np.quantile(conditional, [0.025, 0.975]))
    assert rows["rr25"]["delta"] == pytest.approx((9 - 20) * 0.5 / 40)
    assert result["contrasts"]["full - tied_within"]["outside_nll"]["ci95"] == [0.0, 0.0]
    assert result["support"]["effective_components"] == pytest.approx(40**2 / (20**2 + 20))


@pytest.mark.parametrize(
    "start,target,ids,arms,options",
    [
        ([0, 1, 0], [-1, -1], [0, 1], readers([], [0.0, 0.0]), {}),
        ([0, 1], [1], [0], readers([1], [0]), {}),
        ([0, 1], [0], [-1], readers([1], [0]), {}),
        ([0, 1], [0], [0], readers([np.nan], [0]), {}),
        ([0, 1], [0], [0], readers([0], [np.inf]), {}),
        ([0, 1], [0], [0], readers([0], [0]), dict(full_width=[1])),
        ([0, 1], [-1], [0], readers([0], [0]), dict(full_width=[1], full_present=[True])),
        ([0, 1], [0], [0], readers([0], [0]), dict(masks={"wrong": [1]})),
        ([0, 1], [0], [0], readers([0], [0]) | {"tied_within": ([0.0], [1.0])}, {}),
    ],
)
def test_reject_malformed_axes_missing_scores_or_changed_tied_outside(start, target, ids, arms, options):
    with pytest.raises(ValueError):
        grade(start, target, ids, arms, **options)
