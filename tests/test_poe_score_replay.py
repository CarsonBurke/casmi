import numpy as np
import polars as pl
import pytest

from casmi.studies import poe
from casmi.studies.compact_poe import digest
from casmi.studies.poe_score_replay import (
    assert_rr_exact,
    blend_scores,
    candidate_rr,
    replay_features,
    validate_receipt,
)


def test_fold_replay_matches_original_full_design_and_candidate_scores():
    rng = np.random.default_rng(8)
    qid = np.repeat(np.arange(10), 4)
    truth = np.arange(len(qid)) % 4 == 1
    truth[qid == 9] = False
    data = pl.DataFrame({"qid": qid, "is_true": truth, "x": rng.normal(size=len(qid)),
                         "y": rng.normal(size=len(qid)), "flag": rng.random(len(qid)) > .5})
    data = data.with_columns(pl.when(pl.int_range(0, pl.len()) == 3).then(None).otherwise(pl.col("x")).alias("x"))
    clear = data.with_columns(pl.when(pl.col("is_true")).then(False).otherwise(pl.col("flag")).alias("flag"))
    q = pl.DataFrame({"qid": np.arange(10), "fold": np.arange(10) % 5, "wh": [0., *range(1, 10)]})
    cont, flags = ["y", "x"], ["flag"]  # Saved order differs from table order.
    theta = [rng.normal(size=2 * poe.KNOTS + 1) for _ in range(5)]
    expected, expected_sc, expected_rr = np.empty(len(qid)), np.empty(len(qid)), np.zeros(10)
    for k in range(5):
        train_q = q.filter((pl.col("fold") != k) & (pl.col("wh") > 0))["qid"].to_numpy()
        stats = {}
        for name in cont:
            x = data[name].filter(np.isin(qid, train_q)).cast(pl.Float64).fill_nan(None).drop_nulls().to_numpy()
            stats[name] = float(x.mean()), float(x.std()) or 1.
        a, c = poe.Design(data, cont, flags, stats), poe.Design(clear, cont, flags, stats)
        held = poe.Lists(qid, truth, q.filter(pl.col("fold") == k)["qid"].to_numpy())
        s = poe.score_rows(theta[k], a.idx, a.frac, a.flags, held.rows, a.flag_off)
        sc = s.copy()
        sc[held.true_flat] = poe.score_rows(theta[k], c.idx, c.frac, c.flags, held.true_rows, c.flag_off)
        expected[held.rows], expected_sc[held.rows] = s, sc
        expected_rr[held.qids] = ((1 - poe.NON_NP_SHARE) * poe.expected_tie_rr(held.pad(s), held)
                                 + poe.NON_NP_SHARE * poe.expected_tie_rr(held.pad(sc), held))
    s, sc, rr = replay_features(data, clear, q, cont, flags, lambda k: theta[k])
    np.testing.assert_array_equal(s, expected)
    np.testing.assert_array_equal(sc, expected_sc)
    assert_rr_exact(rr, expected_rr)
    with pytest.raises(ValueError, match="refusing"):
        assert_rr_exact(rr, expected_rr + .0001)


def test_candidate_score_ensemble_differs_from_mean_query_rr_and_keeps_expected_ties():
    qid, true, qids = np.array([1, 1, 1]), np.array([True, False, False]), np.array([1])
    a, b = np.array([3., 2., 0.]), np.array([0., 2., 3.])
    s, sc = blend_scores([(a, a), (b, b)], [.5, .5])
    rr = candidate_rr(qid, true, qids, s, sc)
    np.testing.assert_allclose(rr, [(.5 + 1/3) / 2])
    assert rr[0] != (candidate_rr(qid, true, qids, a, a)[0] + candidate_rr(qid, true, qids, b, b)[0]) / 2
    tied = candidate_rr(qid, true, qids, np.ones(3), np.ones(3))
    np.testing.assert_allclose(tied, [(1 + .5 + 1/3) / 3])


@pytest.mark.parametrize("weights", [[.5], [.5, -.5], [float("nan"), 1.], [.2, .2]])
def test_invalid_ensemble_weights_rejected(weights):
    a = np.ones(3)
    with pytest.raises(ValueError):
        blend_scores([(a, a), (a, a)], weights)


def test_receipt_rejects_cross_protocol_or_model_swap_and_changed_scores(tmp_path):
    path = tmp_path / "scores.npz"
    np.savez(path, s=np.ones(3), sc=np.ones(3))
    receipt = {"model": "base", "protocol": "full", "rr_exact": True, "score_sha256": digest(path)}
    validate_receipt(receipt, "base", "full", path)
    with pytest.raises(ValueError, match="identity"):
        validate_receipt(receipt, "base", "route_free", path)
    with pytest.raises(ValueError, match="identity"):
        validate_receipt(receipt, "v3_add", "full", path)
    np.savez(path, s=np.zeros(3), sc=np.ones(3))
    with pytest.raises(ValueError, match="changed"):
        validate_receipt(receipt, "base", "full", path)
