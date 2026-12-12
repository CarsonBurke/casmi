"""`casmi.omni.panelread`: the panel's rows joined to every score on (qid, ik14) and cut to rows with a metric key;
per-query RR over the list as issued; per-query z-scores; the one-weight fusion recovers a known weight and is
cross-fitted (no fold reads at its own weight); the paired read."""

from __future__ import annotations

import zlib

import numpy as np
import polars as pl
import pytest

from casmi.omni import panelread as pr


def _panel(root):
    """Two queries; input row 0 is molecule b (answers' qid 1), row 1 is molecule a."""
    (root / "input").mkdir(parents=True)
    pl.DataFrame({"molecule_id": ["b", "a"], "spectra": [[0], [1]]}).write_parquet(root / "input/queries.parquet")
    pl.DataFrame({"qid": [0, 1], "molecule_id": ["a", "b"], "key": ["KA", "KB"], "formula": ["FA", "FB"]}
                 ).write_parquet(root / "answers.parquet")


def test_rows_join_scores_and_incumbents_and_drop_keyless_rows(tmp_path):
    out, panel, work = tmp_path / "out", tmp_path / "panel", tmp_path / "work"
    (out / "scores").mkdir(parents=True)
    (work / "shortlist").mkdir(parents=True)
    _panel(panel)
    keys = {"qid": pl.Series([1, 0, 0, 0], dtype=pl.UInt32), "ik14": ["a", "b", "c", "d"]}
    pl.DataFrame(keys | {"key": ["KA", "KB", "KC", None], "formula": ["FA", "FB", "FX", "FB"],
                         "is_true": [True, True, False, False]}).write_parquet(out / "table.parquet")
    pl.DataFrame(keys | {"score": [1.0, 2.0, 3.0, 4.0]}).write_parquet(out / "scores/omni.parquet")
    pl.DataFrame({"qid": pl.Series([0, 0, 1], dtype=pl.UInt32), "ik14": ["c", "b", "a"], "score": [7.0, 8.0, 9.0]}
                 ).write_parquet(work / "shortlist/stage1.parquet")
    t, found = pr.rows(out, panel, work, ["omni"])
    assert found == ["stage1"]
    assert t["ik14"].to_list() == ["b", "c", "a"]  # by qid, keyless "d" dropped
    assert t["truth_formula"].to_list() == ["FB", "FB", "FA"]
    assert t["in_formula"].to_list() == [True, False, True]
    assert t["omni"].to_list() == [2.0, 3.0, 1.0] and t["stage1"].to_list() == [8.0, 7.0, 9.0]




def test_a_roster_build_keeps_its_sample_weights_and_needs_no_incumbents(tmp_path):
    # A served-roster build: no bench work directory, and per_query must see n_formula to read the whole roster.
    out, panel = tmp_path / "out", tmp_path / "panel"
    (out / "scores").mkdir(parents=True)
    _panel(panel)
    keys = {"qid": pl.Series([0, 0, 0], dtype=pl.UInt32), "ik14": ["a", "x", "y"]}
    pl.DataFrame(keys | {"key": ["KA", "KX", "KY"], "formula": ["FA"] * 3, "is_true": [True, False, False],
                         "n_formula": [11] * 3}).write_parquet(out / "table.parquet")
    pl.DataFrame(keys | {"score": [2.0, 3.0, 1.0]}).write_parquet(out / "scores/omni.parquet")
    t, found = pr.rows(out, panel, None, ["omni"])
    assert found == [] and t["n_formula"].to_list() == [11] * 3
    # The rival above stands for 5 of the formula's 10 other identities: the truth ranks 6th.
    np.testing.assert_allclose(pr.per_query(t, t["omni"].to_numpy()), pr.roster_rr(t, t["omni"].to_numpy()))
    np.testing.assert_allclose(pr.per_query(t, t["omni"].to_numpy()), [1 / 6])

def test_per_query_rr_reads_the_truths_place_and_skips_queries_without_one():
    t = pl.DataFrame({"qid": [0, 0, 0, 1, 1], "key": ["a", "b", "c", "d", "e"],
                      "is_true": [False, True, False, False, False]})
    rr = pr.per_query(t, np.array([3.0, 2.0, 1.0, 1.0, 2.0]))
    assert rr[0] == pytest.approx(0.5) and np.isnan(rr[1])


def test_zscore_is_per_query_and_keeps_nan():
    t = pl.DataFrame({"qid": [0, 0, 1, 1, 1]})
    z = pr.zscore(t, np.array([1.0, 3.0, 5.0, 5.0, np.nan]))
    assert z[0] == pytest.approx(-z[1]) and z[0] < 0
    assert z[2:4].tolist() == [0.0, 0.0] and np.isnan(z[4])


def test_fuse_recovers_the_generating_weight_and_cross_fits():
    """Truth's logits are z(a) + 2 z(b) under the conditional logit: each fold's weight is near 2; a fold's rows
    are read at the other folds' weight (a weight differs per fold)."""
    rng = np.random.default_rng(0)
    n, rows = 3000, 8
    a, b = rng.normal(size=n * rows), rng.normal(size=n * rows)
    s = (a + 2 * b).reshape(n, rows)
    g = s + rng.gumbel(size=s.shape)
    y = np.zeros_like(s, bool)
    y[np.arange(n), g.argmax(1)] = True
    t = pl.DataFrame({"qid": np.repeat(np.arange(n), rows), "is_true": y.ravel(),
                      "truth_formula": [f"F{i}" for i in np.repeat(np.arange(n), rows)]})
    fused, ws = pr.fuse(t, a, b)
    assert len(ws) == pr.FOLDS and len(set(ws)) == pr.FOLDS
    assert all(abs(w - 2) < 0.25 for w in ws)
    za, zb = pr.zscore(t, a), pr.zscore(t, b)
    fold = np.array([zlib.crc32(f.encode()) % pr.FOLDS for f in t["truth_formula"].to_list()])
    for f, w in enumerate(ws):
        assert np.allclose(fused[fold == f], za[fold == f] + w * zb[fold == f])


def test_paired_reads_only_queries_both_read():
    rng = np.random.default_rng(0)
    p = pr.paired(np.array([1.0, 0.5, np.nan, 0.2]), np.array([0.5, 0.5, 1.0, np.nan]), rng)
    assert p["n"] == 2 and p["diff"] == pytest.approx(0.25)
    assert p["ci90"][0] <= p["diff"] <= p["ci90"][1]


def test_fit_weight_leaves_out_queries_whose_truth_is_unscored():
    """A query whose true row one score leaves unscored carries no label: kept, it would only pull w toward a flat
    fusion. Blanking zb's truth in 30% of queries leaves the fit at the generating 2."""
    rng = np.random.default_rng(1)
    n, rows = 3000, 8
    za, zb = rng.normal(size=(n, rows)), rng.normal(size=(n, rows))
    y = np.zeros((n, rows), bool)
    y[np.arange(n), (za + 2 * zb + rng.gumbel(size=za.shape)).argmax(1)] = True
    zb[(rng.random(n) < 0.3)[:, None] & y] = np.nan
    g = np.repeat(np.arange(n), rows)
    assert abs(pr.fit_weight(za.ravel(), zb.ravel(), g, y.ravel().astype(float)) - 2) < 0.2


def test_fuse_reads_a_row_one_score_leaves_unscored_at_that_scores_mean():
    t = pl.DataFrame({"qid": [0, 0, 0], "is_true": [True, False, False], "truth_formula": ["F"] * 3})
    fused, _ = pr.fuse(t, np.array([3.0, 2.0, np.nan]), np.array([np.nan, 1.0, np.nan]))
    assert np.isfinite(fused[:2]).all() and np.isnan(fused[2])


def test_reads_using_an_incumbent_are_leaky():
    assert pr.leaky("F") and pr.leaky("omni+wq") and pr.leaky("F+wq")
    assert not pr.leaky("omni") and not pr.leaky("kin2")


def _roster(n_formula, scores, hard=None):
    """One query's served-roster rows: the truth first (score 0), then its sampled rivals."""
    n = len(scores) + 1
    t = pl.DataFrame({"qid": [0] * n, "is_true": [True] + [False] * (n - 1), "n_formula": [n_formula] * n,
                      "key": [f"K{i}" for i in range(n)]})
    if hard is not None:
        t = t.with_columns(hard=pl.Series([False, *hard]))
    return t, np.array([0.0, *scores])


def test_an_exhaustive_roster_sample_reads_as_the_list_itself():
    t, s = _roster(5, [1.0, -1.0, 2.0, -3.0])  # every identity of the formula: weights 1
    assert pr.roster_rr(t, s) == pytest.approx(pr.grouped_rr(np.array([0]), t["is_true"].to_numpy(), s))
    assert pr.roster_rr(t, s)[0] == pytest.approx(1 / 3)


def test_uniform_rows_stand_for_their_share_of_the_formula():
    t, s = _roster(201, [1.0] + [-1.0] * 99)  # 1 of 100 draws above, of 200 others: 2 identities above
    assert pr.roster_rr(t, s)[0] == pytest.approx(1 / 3)
    t, s = _roster(1001, [1.0, -1.0, -1.0, -1.0])  # 1 of 4 above, of 1000: 250 above, past rank 25
    assert pr.roster_rr(t, s)[0] == 0.0


def test_hard_rows_count_once_and_leave_the_uniform_share_of_the_rest():
    # 2 hard rows (1 above), 4 uniform outside them (1 above) of the 101 - 1 - 2 = 98 others: 1 + 98 / 4 above.
    t, s = _roster(101, [5.0, -5.0, 1.0, -1.0, -1.0, -1.0], hard=[True, True, False, False, False, False])
    h = lambda x: sum(1 / r for r in range(1, int(x) + 1))  # noqa: E731
    assert pr.roster_weights(t).tolist() == [0.0, 1.0, 1.0, 24.5, 24.5, 24.5, 24.5]
    assert pr.roster_rr(t, s)[0] == pytest.approx(0.0)  # 25.5 identities above: past rank 25
    t, s = _roster(9, [5.0, -5.0, 1.0, -1.0], hard=[True, True, False, False])  # 1 + 6 / 2 = 4 above
    assert pr.roster_rr(t, s)[0] == pytest.approx(h(5) - h(4))


def test_an_unscored_truth_is_a_miss_and_unscored_rivals_rank_below():
    t, s = _roster(3, [np.nan, -1.0])
    assert pr.roster_rr(t, s)[0] == pytest.approx(1.0)
    s[0] = np.nan
    assert pr.roster_rr(t, s)[0] == 0.0
