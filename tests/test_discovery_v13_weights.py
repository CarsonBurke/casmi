import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.decision import Arm2CrossChannelInterleave
from scripts.discovery.v13_weights import make_heads, release_features, shapley, summarize


def test_allocation_averages_interactions_and_accounts_for_both_signs():
    # Baseline + contributions 0.2, -0.1 and joint interaction +0.4
    y = np.array([[0.3, 0.5, 0.2, 0.8], [1, 1, 1, 1]])
    np.testing.assert_allclose(shapley(y, 2), [[0.4, 0.1], [0, 0]], atol=1e-14)
    with pytest.raises(ValueError, match="coalition"):
        shapley(y, 3)


def test_original_slot_and_final_leader_are_distinct():
    # Member led the reranked candidate by three slots, but an alternative hypothesis was first.
    leader = release_features(np.array([-2.0]), np.array([-5.0]))
    slot = release_features(np.array([-2.0]), np.array([-1.0]))
    np.testing.assert_allclose(leader, [[0, np.log(0.4)]])
    np.testing.assert_allclose(slot, [[1, np.log(2)]])
    with pytest.raises(ValueError, match="missing"):
        release_features(np.zeros(1), np.array([-np.inf]))


def example(target):
    return make_heads(
        4,
        np.array([0, 0, 0, 0, 1, 2]),
        np.array([0, 0, 1, 1, 1, 0], bool),
        np.array([1, 2, 1, 2, 1, 1]),
        np.zeros(6),
        np.array(["C", "E", "A", "D", "A", "B"], dtype="S14"),
        np.asarray(target, dtype=bool),
    )


def test_equal_heads_preserve_key_ties_single_sided_and_empty_questions():
    heads = example([1, 0, 0, 0, 1, 0])
    logp = heads.conditional([1, 1], [1, 1])
    np.testing.assert_allclose(np.exp(logp).sum(2), [[1, 1], [0, 1], [1, 0], [0, 0]])
    odds = np.tile([0, -3, 3], (4, 1))
    rr, hyp = heads.grade(logp, odds)
    np.testing.assert_allclose(rr, [[0.5, 1, 1 / 3], [1, 1, 1], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(hyp, [[1, 0, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0]])
    duplicate = example([1, 0, 1, 0, 1, 0])
    with pytest.raises(ValueError, match="duplicate targets"):
        duplicate.grade(logp, odds)


def test_threshold_grades_match_brute_force_and_keep_tail_unreachable():
    n = 7
    keys = np.array([f"{j:014d}" for j in range(62 * n)], dtype="S14")
    owner = np.repeat(np.arange(n), 62)
    source = np.arange(62 * n) % 2 == 1
    rank = np.tile(np.arange(62) // 2 + 1, n)
    target = 62 * np.arange(n) + np.array([0, 1, 8, 11, 47, 49, 50])
    selected = np.isin(np.arange(len(keys)), target)
    gaps = -(rank - 1) / (1.0 + source) / 6
    heads = make_heads(n, owner, source, rank, gaps, keys, selected)
    logp = heads.conditional([1.32, 1.75], [0.7, 1.2])
    odds = np.tile([-4.1, -0.65, 0.1, 1.2, 7], (n, 1))
    rr, hyp = heads.grade(logp, odds)
    for i in range(n):
        for j, shift in enumerate(odds[i]):
            scores = logp[i].copy()
            scores[1] += shift
            order = np.lexsort((heads.key_order[i].ravel(), -scores.ravel()))[:25]
            hit = np.nonzero(heads.target[i].ravel()[order])[0]
            assert rr[i, j] == (1 / (1 + hit[0]) if len(hit) else 0)
            assert hyp[i, j] == (order[0] >= 25)


def test_joint_family_resampling_preserves_correlated_queries():
    groups = np.repeat(np.arange(5), 2)
    mask = np.arange(10) % 2 == 0
    values = np.where(mask, 1.0, -1.0)
    out = summarize(groups, {"members": mask, "masked": ~mask}, {"x": values})
    np.testing.assert_allclose(out["mixed"]["x"], [0.7, 0.7, 0.7])


@pytest.fixture
def reranked():
    # A and B led at release. C and D win Arm 1, with E ahead of B among
    # covered members. Neither hypothesis's absence value should be read.
    slots = pl.DataFrame(
        {
            "qid": [1] * 5,
            "ik14": list("ABCDE"),
            "release": [-1.0, -2.0, -4.0, -3.0, -5.0],
            "member": [False, True, False, True, True],
            "written": [False] * 5,
            "f0": [0.0, 1.0, 2.0, 3.0, 4.0],
            "s": [9.0, 8.0, 7.0, 6.0, 5.0],
            "s2": [9.0, 8.0, 7.0, 6.0, 5.0],
            "e2e_p_absent": [0.1, 0.2, 0.3, None, 0.9],
            "specuni_p_absent": [0.8] * 5,
            "__g_c2": [0.25] * 5,
        }
    )
    return slots, np.array([-4, -5, -3, -1, -2]), np.array([1.0, np.nan, 2.0, np.nan, np.nan])


@pytest.fixture
def v13_arm2():
    path = Path(__file__).resolve().parents[1] / "configs/v13_v8contract_cleanlib_bundle.json"
    return json.loads(path.read_text())["arm2_cross_channel"]


@pytest.mark.parametrize("post", [False, True])
@pytest.mark.parametrize("skip_missing", [False, True])
def test_arm2_release_and_absence_controls_are_independent(reranked, v13_arm2, post, skip_missing):
    base = Arm2CrossChannelInterleave.from_dict(v13_arm2)
    arm = replace(base, use_post_slotfill_h1_rel=post, first_non_null_p_absent=skip_missing)
    assert Arm2CrossChannelInterleave.from_dict(json.loads(json.dumps(arm.to_dict()))) == arm
    ref = base.channel_arrays(*reranked)
    got = arm.channel_arrays(*reranked)
    for key in ("qid", "hyp", "rank_ch", "gap_ch"):
        np.testing.assert_array_equal(got[key], ref[key])
    expected = ref["X_pi"].copy()
    np.testing.assert_allclose(expected[0, :2], [0.0, np.log(3 / 4)])
    assert expected[0, 3] == 0.0
    if post:
        expected[:, :2] = release_features(np.array([-2.0]), np.array([-1.0]))
    if skip_missing:
        expected[:, 3] = 0.4
    np.testing.assert_array_equal(got["X_pi"], expected)
    # The gated variant of the release term used by v12 follows only rank.
    assert got["q_abs"]["inc_g"].item() == 0.25 * expected[0, 1]

    # A strictly ordered fixture lets us independently impose the read on
    # the leaders themselves without changing any other inputs to the scores.
    slots, scores, m = reranked
    if post:
        slots = slots.with_columns(release=pl.Series([-4.0, -3.0, -1.0, -2.0, -5.0]))
    if skip_missing:
        slots = slots.with_columns(pl.col("e2e_p_absent").fill_null(0.9))
    want_score, want_pi = base.score(slots, scores, m)
    score, pi = arm.score(*reranked)
    np.testing.assert_array_equal(score, want_score)
    assert pi.equals(want_pi)


@pytest.mark.parametrize("post", [False, True])
def test_old_bundles_resolve_the_coupled_flag_once(reranked, v13_arm2, post):
    legacy = Arm2CrossChannelInterleave.from_dict({**v13_arm2, "use_post_slotfill_h1_rel": post})
    for arm in (legacy, replace(legacy, use_post_slotfill_h1_rel=not post)):
        assert arm.channel_arrays(*reranked)["X_pi"][0, 3] == (0.4 if post else 0.0)
    # Fallback to SpecUni occurs on the leader before looking at other members.
    fallback = replace(legacy, e2e_only_p_absent=False)
    assert fallback.channel_arrays(*reranked)["X_pi"][0, 3] == 0.8 - 0.5


def test_uncovered_members_and_hypothesis_only_queries_stay_neutral(reranked, v13_arm2):
    slots, scores, m = reranked
    slots = slots.with_columns(
        qid=pl.Series([1, 1, 2, 1, 3]),
        e2e_p_absent=pl.Series([0.1, np.nan, 0.3, None, 0.9]),
    )
    arm = replace(Arm2CrossChannelInterleave.from_dict(v13_arm2), first_non_null_p_absent=True)
    got = arm.channel_arrays(slots, scores, m)
    np.testing.assert_array_equal(got["X_pi"][:, 3], [0.0, 0.0, 0.0, 0.0, 0.4])


def test_arm2_fit_preserves_the_selected_absence_policy(reranked):
    slots, scores, m = reranked
    owners = pl.DataFrame({"qid": [1], "cls": ["C3"]})
    truth = slots["ik14"].to_numpy() == "C"

    def fit(frame, **kwargs):
        return Arm2CrossChannelInterleave.fit(
            frame,
            scores,
            m,
            truth,
            owners,
            pi_feature_names=("e2e_p_absent_c",),
            e2e_only_p_absent=True,
            **kwargs,
        )

    rank_only = fit(slots, use_post_slotfill_h1_rel=True)
    assert rank_only == replace(
        fit(slots.with_columns(pl.col("e2e_p_absent").fill_null(0.5))), use_post_slotfill_h1_rel=True
    )
    covered = fit(slots, first_non_null_p_absent=True)
    assert covered.first_non_null_p_absent and covered.pi_weights[0] > 0.0
    assert covered == replace(
        fit(slots.with_columns(pl.col("e2e_p_absent").fill_null(0.9))), first_non_null_p_absent=True
    )


def test_deployed_arm1_reliability_reads_pmi_before_slotfill():
    from casmi.v8_unify.decision import query_c2_reliability_features

    rows = pl.DataFrame({"qid": [0] * 2, "q": [-1.0, -3.0], "prior": [-6.0, -6.0], "s2": [0.9, 0.4]})
    original = query_c2_reliability_features(rows)
    restored = query_c2_reliability_features(rows.with_columns(pmi=pl.col("q") - pl.col("prior")))
    np.testing.assert_array_equal(original[:, :2], 0)
    np.testing.assert_array_equal(restored[:, :2], 1)
    np.testing.assert_array_equal(original[:, 2:], restored[:, 2:])
