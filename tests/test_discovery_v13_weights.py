import numpy as np
import pytest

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


def test_deployed_flag_changes_absence_evidence_too_so_intervene_only_on_rank_columns():
    import polars as pl

    from casmi.v8_unify.decision import Arm2CrossChannelInterleave
    from scripts.discovery.v13_weights import TERMS

    # An original top hypothesis was displaced by another hypothesis. The top
    # member has no absence read, while the second has a non-neutral value.
    slots = pl.DataFrame(
        {
            "qid": [1] * 4,
            "ik14": ["A", "B", "C", "D"],
            "release": [-1.0, -2.0, -3.0, -4.0],
            "member": [False, True, False, True],
            "written": [False] * 4,
            "f0": [0.0, 1.0, 2.0, 3.0],
            "s": [9.0, 8.0, 7.0, 6.0],
            "s2": [9.0, 8.0, 7.0, 6.0],
            "e2e_p_absent": [None, None, None, 0.9],
        }
    )

    def read(post):
        return Arm2CrossChannelInterleave._extract_channel_arrays(
            slots,
            np.array([-3.0, -2.0, -1.0, -4.0]),
            np.array([1.0, np.nan, 2.0, np.nan]),
            TERMS[1:],
            use_post_slotfill_h1_rel=post,
            e2e_only_p_absent=True,
        )["X_pi"][0]

    default, post = read(False), read(True)
    original = release_features(np.array([-2.0]), np.array([-1.0]))[0]
    np.testing.assert_allclose(default[:2], [0.0, np.log(2 / 3)])
    np.testing.assert_allclose(post[:2], original)
    assert default[3] == 0.0 and post[3] == pytest.approx(0.4)
    np.testing.assert_allclose(default[[2, 4, 5]], post[[2, 4, 5]])


def test_deployed_arm1_reliability_reads_pmi_before_slotfill():
    import polars as pl

    from casmi.v8_unify.decision import query_c2_reliability_features

    rows = pl.DataFrame({"qid": [0] * 2, "q": [-1.0, -3.0], "prior": [-6.0, -6.0], "s2": [0.9, 0.4]})
    original = query_c2_reliability_features(rows)
    restored = query_c2_reliability_features(rows.with_columns(pmi=pl.col("q") - pl.col("prior")))
    np.testing.assert_array_equal(original[:, :2], 0)
    np.testing.assert_array_equal(restored[:, :2], 1)
    np.testing.assert_array_equal(original[:, 2:], restored[:, 2:])
