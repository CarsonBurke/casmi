"""The novelty model (`casmi.novelty`): the nest mixture's order, query features and the fold classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import casmi.novelty as novelty
from casmi.novelty import Lists, Peaks, fit_oof, mixture_scores, predict, query_features, query_fold_map


def test_the_worktree_module_is_the_source_under_test():
    assert Path(novelty.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/casmi/novelty.py"


def order(qid: np.ndarray, score: np.ndarray, q: int) -> list[int]:
    rows = np.flatnonzero(qid == q)
    return rows[np.argsort(-score[rows], kind="stable")].tolist()


def test_log_softmax_normalises_within_each_query_and_mask():
    lists = Lists(np.array([0, 0, 0, 1, 1]))
    m = np.array([True, True, False, True, True])
    ls = lists.log_softmax(np.array([1.0, 2.0, 50.0, -3.0, 0.0]), m)
    assert np.exp(ls[:2]).sum() == pytest.approx(1.0) and np.exp(ls[3:]).sum() == pytest.approx(1.0)
    assert ls[2] == -np.inf


def test_log_softmax_ignores_missing_scores_and_handles_an_empty_nest():
    lists = Lists(np.array([0, 0, 0, 1, 1]))
    x = np.array([np.nan, -np.inf, 2.0, np.nan, -np.inf])
    with np.errstate(all="raise"):
        score = lists.log_softmax(x, np.ones(5, bool))
    np.testing.assert_array_equal(score, [-np.inf, -np.inf, 0.0, -np.inf, -np.inf])
    np.testing.assert_array_equal(lists.top(x, np.ones(5, bool)), [2, -1])


def test_missing_runner_up_is_missing_instead_of_a_zero_margin():
    f = query_features(shortlist().filter(pl.col("ik14").is_in(["A", "B"])),
                       pl.DataFrame({"qid": [0], "n_spec": [1]}))
    assert f["s2_known_12"].is_nan().all() and f["s2_novel_12"].is_nan().all()


def test_query_features_handle_missing_scores_without_overflow():
    cands = shortlist().with_columns(pl.Series("rank_score", [1.0, np.nan, -np.inf, np.nan, None, -np.inf]))
    with np.errstate(all="raise"):
        f = query_features(cands, pl.DataFrame({"qid": [0, 1], "n_spec": [1, 2]}))
    assert f["s2_max_known"].to_list()[0] == 1.0
    assert f["s2_max_known"].is_nan()[1] and f["s2_max_novel"].is_nan().all()
    assert f["s2_ent_known"].to_list() == [0.0, 0.0]
    assert f["n_novel_top10"].to_list() == [0.0, 0.0]
    assert f["n_formulas_top10"].to_list() == [1.0, 0.0]
    assert f["same_formula_tops"].is_nan().all()
    assert not np.isinf(f.drop("qid").to_numpy()).any()


@pytest.mark.parametrize("count", [0.0, -1.0, np.nan, None])
def test_query_features_reject_invalid_spectrum_counts(count):
    with pytest.raises(ValueError, match="spectrum count"):
        query_features(shortlist(), pl.DataFrame({"qid": [0, 1], "n_spec": [count, 2.0]}))


def test_query_features_accept_an_empty_shortlist():
    f = query_features(shortlist().head(0), pl.DataFrame({"qid": [0, 1], "n_spec": [1, 2]}))
    assert f.height == 0 and "s2_gap_raw" in f.columns


def test_unknown_formulas_are_missing_evidence():
    cands = shortlist().with_columns(pl.Series("formula", ["C2H6O", None, "C2H7N", None, None, None]))
    f = query_features(cands, pl.DataFrame({"qid": [0, 1], "n_spec": [1, 2]}))
    assert f["same_formula_tops"].is_nan().all()
    assert f["n_formulas_top10"][0] == 2.0 and f["n_formulas_top10"].is_nan()[1]


def test_query_fold_map_preserves_membership_when_queries_are_missing():
    ref = pl.DataFrame({"qid": [0, 1, 2, 3], "fold": [4, 2, 0, 3]})
    np.testing.assert_array_equal(query_fold_map(pl.Series("qid", [3, 0]), ref), [3, 4])
    with pytest.raises(ValueError, match="missing"):
        query_fold_map(pl.Series("qid", [4]), ref)
    with pytest.raises(ValueError, match="one row"):
        query_fold_map(pl.Series("qid", [0]), pl.concat([ref, ref.head(1)]))


def peak_dump(tmp_path):
    pl.DataFrame({"qid": [0, 0], "ik14": ["A", "B"], "peak_off": [0, 2], "n_peaks": [2, 2]}).write_parquet(
        tmp_path / "cands.parquet")
    pl.DataFrame({"qid": [0], "peak_off": [0], "n_peaks": [2]}).write_parquet(tmp_path / "queries.parquet")
    np.save(tmp_path / "w.npy", np.array([0.25, 0.75]))
    np.save(tmp_path / "dens.npy", np.array([1, 2, 3, 4], np.float16))


def test_peak_features_align_subset_rows_and_preserve_missing_queries(tmp_path):
    peak_dump(tmp_path)
    cands = shortlist().filter(pl.col("ik14").is_in(["B", "D"]))
    pk = Peaks(tmp_path, cands, Lists(cands["qid"].to_numpy()))
    np.testing.assert_array_equal(pk.of(np.array([0, 1])), [3.0, 4.0])
    mean = pk.mean(pk.of(np.array([0, 1])), np.array([1, 1]))
    assert mean[0] == pytest.approx(3.75) and np.isnan(mean[1])


def test_peak_dump_rejects_counts_that_would_overwrite_another_query(tmp_path):
    peak_dump(tmp_path)
    pl.DataFrame({"qid": [0], "peak_off": [0], "n_peaks": [1]}).write_parquet(tmp_path / "queries.parquet")
    cands = shortlist().filter(pl.col("ik14") == "B")
    with pytest.raises(ValueError, match="peak dump"):
        Peaks(tmp_path, cands, Lists(cands["qid"].to_numpy()))


def test_the_mixture_keeps_each_nest_in_stage_2_order_and_follows_the_nest_probability():
    qid = np.zeros(6, np.int64)
    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    novel = np.array([False, True, False, True, False, True])
    sure_novel = mixture_scores(qid, s, novel, np.array([20.0]), temperature=1.0, shift=0.0)
    sure_known = mixture_scores(qid, s, novel, np.array([-20.0]), temperature=1.0, shift=0.0)
    assert order(qid, sure_novel, 0) == [1, 3, 5, 0, 2, 4]
    assert order(qid, sure_known, 0) == [0, 2, 4, 1, 3, 5]
    # Undecided: each nest's best first; within a nest stage 2's order whatever the probability.
    mid = mixture_scores(qid, s, novel, np.array([0.0]), temperature=1.0, shift=0.0)
    o = order(qid, mid, 0)
    assert o[:2] == [0, 1] and [r for r in o if novel[r]] == [1, 3, 5] and [r for r in o if not novel[r]] == [0, 2, 4]


def test_the_mixture_reorders_only_each_querys_top():
    qid = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([4.0, 3.0, 2.0, 1.0, 1.0, 0.5])
    novel = np.array([False, False, True, True, True, False])
    out = mixture_scores(qid, s, novel, np.array([20.0, 20.0]), top=2)
    assert order(qid, out, 0) == [0, 1, 2, 3]  # the novel rows are beyond the top 2
    assert order(qid, out, 1) == [4, 5]
    assert out[:4].min() > -np.inf and (out[[0, 1]] > out[[2, 3]].max()).all()


def test_the_mixture_keeps_missing_scores_last_and_accepts_empty_input():
    qid = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([4.0, np.nan, 2.0, -np.inf, np.nan, -np.inf])
    novel = np.array([False, False, True, True, True, False])
    with np.errstate(all="raise"):
        out = mixture_scores(qid, s, novel, np.array([20.0, 20.0]))
    assert order(qid, out, 0) == [2, 0, 1, 3]
    assert not np.isnan(out).any()
    assert mixture_scores(np.array([], int), np.array([]), np.array([], bool), np.array([])).size == 0


@pytest.mark.parametrize("kwargs", [{"temperature": 0.0}, {"temperature": np.nan}, {"top": -1},
                                    {"shift": np.inf}])
def test_the_mixture_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        mixture_scores(np.array([0]), np.array([1.0]), np.array([True]), np.array([0.0]), **kwargs)


def shortlist() -> pl.DataFrame:
    """Two queries: in 0 a novel candidate leads stage 2, in 1 a known one does."""
    return pl.DataFrame({
        "qid": [0, 0, 0, 1, 1, 1], "ik14": ["A", "B", "C", "D", "E", "F"],
        "in_pubchem": [True, False, True, True, False, None], "in_coconut": [False] * 6, "in_lotus": [False] * 6,
        "in_library": [False] * 6, "smiles": ["CCO", "CCCO", "CCN", "c1ccccc1O", "c1ccccc1N", "CC"],
        "formula": ["C2H6O", "C3H8O", "C2H7N", "C6H6O", "C6H7N", "C2H6"],
        "rank_score": [1.0, 3.0, 0.5, 2.0, 0.0, -1.0], "fwd_ll": [-2.0, -1.0, -3.0, -1.0, -4.0, -5.0],
    })


def test_query_features_read_each_nest_and_the_tops():
    f = query_features(shortlist(), pl.DataFrame({"qid": [0, 1], "n_spec": [1, 2]}))
    assert f["qid"].to_list() == [0, 1]
    np.testing.assert_allclose(f["s2_gap_raw"].to_numpy(), [3.0 - 1.0, 0.0 - 2.0])
    np.testing.assert_allclose(f["fwd_ll_ps_tk"].to_numpy(), [-2.0, -0.5])  # per spectrum
    np.testing.assert_allclose(f["fwd_ll_ps_bgap"].to_numpy(), [-1.0 + 2.0, (-4.0 + 1.0) / 2])
    assert f["first_novel_pos"].to_list() == [0.0, 1.0]
    assert f["n_short_known"].to_list() == [2.0, 1.0]
    # A source a table lacks is missing, not zero.
    assert f["env_np_bk"].is_nan().all()


def test_query_features_ignore_truth_and_evaluation_labels():
    cands = shortlist().with_columns(is_true=pl.lit(False), cls=pl.lit("C2"), pool=pl.lit("pub"))
    q = pl.DataFrame({"qid": [0, 1], "n_spec": [1, 2]})
    before = query_features(cands, q)
    after = query_features(cands.with_columns(is_true=pl.lit(True), cls=pl.lit("C3"), pool=pl.lit("np")), q)
    np.testing.assert_array_equal(before.to_numpy(), after.to_numpy())


def test_fold_boosters_score_their_held_out_queries_and_average_at_test(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.4).astype(float)
    x = np.c_[y + rng.normal(0, 0.7, n), rng.normal(size=n)]
    fold = np.arange(n) % 5
    oof, boosters = fit_oof(x, y, fold, np.ones(n), ["signal", "noise"], rounds=60,
                            params={"min_data_in_leaf": 5})
    assert len(boosters) == 5 and np.isfinite(oof).all()
    assert np.corrcoef(oof, y)[0, 1] > 0.5
    for i, b in enumerate(boosters):
        b.save_model(str(tmp_path / f"fold{i}.txt"))
    logit = predict(tmp_path, pl.DataFrame({"noise": x[:, 1], "signal": x[:, 0]}))
    np.testing.assert_allclose(logit, np.mean([b.predict(x, raw_score=True) for b in boosters], 0))


def test_excluded_queries_do_not_influence_classifier_training():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(150, 2))
    y = (x[:, 0] > 0).astype(float)
    weight = np.r_[np.ones(100), np.zeros(50)]
    fold = np.arange(150) % 2
    params = {"min_data_in_leaf": 5, "num_threads": 1}
    _, ref = fit_oof(x, y, fold, weight, ["signal", "noise"], rounds=60, params=params)
    changed = x.copy()
    changed[100:] *= 1000
    flipped = y.copy()
    flipped[100:] = 1 - flipped[100:]
    _, new = fit_oof(changed, flipped, fold, weight, ["signal", "noise"], rounds=60, params=params)
    for a, b in zip(ref, new, strict=True):
        np.testing.assert_array_equal(a.predict(x), b.predict(x))
