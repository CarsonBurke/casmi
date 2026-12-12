import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from casmi.chem import metric_key
from casmi.eval.pool import merge_generated
from casmi.eval.report import reciprocal_ranks, report, true_ranks
from casmi.metric import MAX_RANK
from casmi.rank import above_stage1, as_non_np, features, fit_oof, named_scores, shortlist, shortlist_view


def _synthetic(n_q: int = 300, n_c: int = 40, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        true = rng.integers(n_c)
        for c in range(n_c):
            is_true = bool(c == true)
            rows.append({
                "qid": q, "ik14": f"K{c:03d}", "formula": f"C{10 + c % 3}H12O2", "query_mass": 200.0, "mono": 200.0,
                "pc_literature": int(rng.poisson(3)), "pc_patents": 0, "pc_synonyms": 1, "pc_n_cids": 1,
                "in_pubchem": True, "in_coconut": False, "in_lotus": False, "in_library": False, "n_ik14": 1,
                "inv_mean": rng.normal() + (2.0 if is_true else 0.0), "is_true": is_true,
            })
    queries = pl.DataFrame({"qid": np.arange(n_q), "pool": "pub", "cls": rng.choice(["C1", "C2", "C3"], n_q),
                            "nn_lib": rng.uniform(0.3, 1.0, n_q)})
    return pl.DataFrame(rows).with_columns(pl.col("qid").cast(pl.UInt32)), queries.with_columns(pl.col("qid").cast(pl.UInt32))


def test_features_relative_to_query():
    cands, _ = _synthetic(n_q=3, n_c=5)
    x, names = features(cands)
    assert x.height == cands.height
    gap = x["inv_mean_gap"].to_numpy()
    assert (gap <= 0).all()
    assert (x.group_by("qid").agg(pl.col("inv_mean_gap").max())["inv_mean_gap"] == 0).all()
    assert "formula_isomers" in names


def test_missing_scores_stay_missing():
    """An unscored candidate (NaN, as older forward score tables have, or null) gets no relative feature,
    rather than the query's best percentile or a NaN query maximum."""
    cands, _ = _synthetic(n_q=1, n_c=5)
    for missing in (float("nan"), None):
        c = cands.with_columns(pl.when(pl.col("ik14") == "K000").then(missing).otherwise(pl.col("inv_mean")).alias("inv_mean"))
        x, _ = features(c)
        assert x["inv_mean_pct"][0] is None and x["inv_mean_gap"][0] is None
        assert x["inv_mean_pct"][1:].max() <= 1 and (x["inv_mean_gap"][1:] <= 0).all()
        assert x["inv_mean_gap"][1:].max() == 0 and x["inv_mean_fmean"].is_not_nan().all()


def test_named_scores_join_as_an_ensemble():
    cands, _ = _synthetic(n_q=3, n_c=5)
    other = named_scores(cands.select("qid", "ik14", (-pl.col("inv_mean")).alias("inv_mean")), "b")
    assert other.columns == ["qid", "ik14", "b.inv_mean"]
    x, names = features(cands.join(other, on=["qid", "ik14"]))
    assert {"inv_mean_gap", "b.inv_mean_gap", "b.inv_mean_pct", "ens_inv_mean_pct"} <= set(names)
    # Opposite scores: each candidate's percentiles sum to 1 + 1/n, so their mean is constant.
    assert np.allclose(x["ens_inv_mean_pct"].to_numpy(), 0.5 + 0.5 / 5)


def test_ranker_learns_informative_score():
    cands, queries = _synthetic()
    random_mrr = np.mean(1 / np.arange(1, 41))
    for max_neg in (None, 5):  # negative subsampling for training still scores every candidate
        oof, _, _ = fit_oof(cands, queries, folds=3, rounds=50, max_neg=max_neg)
        assert np.isfinite(oof).all()
        ranks = true_ranks(cands.with_columns(pl.Series("s", oof), mkey=pl.col("ik14")), "s")["rank"].to_numpy()
        assert np.mean(1 / ranks) > 2 * random_mrr


def test_merge_generated_marks_and_adds():
    cands = pl.DataFrame({
        "qid": [0, 0], "ik14": ["A", "B"], "smiles": ["CCO", "OCC(C)"], "formula": ["C2H6O", "C3H8O"],
        "mono": [46.04, 60.06], "query_mass": [46.04] * 2, "in_pubchem": [True, True], "in_coconut": [False, False],
        "in_lotus": [False, False], "in_library": [False, False], "pc_n_cids": [1, 1], "pc_literature": [0, 0],
        "pc_patents": [0, 0], "pc_synonyms": [0, 0], "is_true": [False, False],
    })
    gen = pl.DataFrame({
        "qid": [0, 0], "ik14": ["C", "A"], "smiles": ["COC", "CCO"], "formula": ["C2H6O"] * 2, "mono": [46.04] * 2,
        "edit_name": ["attach:methyl", "move:hydroxyl"], "seed_np_likeness": [0.0, 0.0], "seed_organisms": [1, 2],
        "seed_literature": [0, 0], "n_routes": [1, 1],
    })
    truth = pl.DataFrame({"qid": [0], "true_key": [metric_key("COC")], "true_formula": ["C2H6O"], "true_smiles": ["COC"]})
    out = merge_generated(cands, gen, truth, workers=1)
    assert out["ik14"].to_list() == ["A", "B", "C"]
    assert out["generated"].to_list() == [True, False, True]
    assert out["is_true"].to_list() == [False, False, True]
    assert out.filter(pl.col("ik14") == "C")["query_mass"].item() == 46.04
    assert out.filter(pl.col("ik14") == "C")["edit_kind"].item() == "attach"


def test_saved_boosters_predict_like_the_folds(tmp_path):
    from casmi.rank import predict, query_folds, save_boosters

    cands, queries = _synthetic(n_q=120)
    oof, _, boosters = fit_oof(cands, queries, folds=3, rounds=20, max_neg=None)
    save_boosters(boosters, tmp_path, {"purpose": "synthetic serialization parity fixture"})
    s = predict(tmp_path, cands.drop("is_true"))
    x, names = features(cands)
    expect = np.mean([b.predict(x.select(names).to_numpy()) for b in boosters], 0)
    assert np.allclose(s, expect)
    # An eval query is scored out of fold by the booster that held it out, as `fit_oof` scored it.
    qids = cands["qid"].to_numpy()
    fold = query_folds(len(np.unique(qids)), 3)[np.unique(qids, return_inverse=True)[1]]
    held = np.where(qids < 100, fold, -1)
    s = predict(tmp_path, cands.drop("is_true"), held)
    assert np.allclose(s[qids < 100], oof[qids < 100]) and np.allclose(s[qids >= 100], expect[qids >= 100])
    with pytest.raises(ValueError, match="held-out folds"):
        predict(tmp_path, cands.drop("is_true"), np.full(cands.height, 3))


def test_non_np_truths_scored_and_trained_on():
    """Truths are NP-database members in 90 % of queries and the spectral score is weak, so a ranker
    trained as is leans on membership; training copies with cleared truths recover the cleared case."""
    cands, queries = _synthetic(n_q=400, n_c=30, seed=1)
    rng = np.random.default_rng(1)
    member_q = rng.random(400) < 0.9
    members = pl.DataFrame({"qid": np.arange(400, dtype=np.uint32), "member": member_q})
    cands = cands.join(members, on="qid").with_columns(
        in_coconut=pl.when(pl.col("is_true")).then(pl.col("member")).otherwise(pl.Series(rng.random(cands.height) < 0.1)),
        inv_mean=pl.col("inv_mean") * 0.5,
    ).drop("member")
    member_truth = cands.filter(pl.col("is_true") & pl.col("in_coconut"))["qid"].to_numpy()

    def mrr(c: pl.DataFrame, s: np.ndarray) -> float:
        return float(np.mean(1 / true_ranks(c.with_columns(pl.Series("s", s), mkey=pl.col("ik14")), "s")["rank"].to_numpy()))

    oof0, non0, _ = fit_oof(cands, queries, folds=4, rounds=60, max_neg=None)
    changed = np.unique(cands["qid"].to_numpy()[oof0 != non0])
    assert set(changed) <= set(member_truth)
    cleared = as_non_np(cands)
    assert not cleared.filter(pl.col("is_true"))["in_coconut"].any()
    oof5, non5, _ = fit_oof(cands, queries, folds=4, rounds=60, max_neg=None, non_np_share=0.5)
    assert mrr(cleared, non5) > mrr(cleared, non0)
    assert mrr(cands, oof0) > mrr(cleared, non0)


def test_stage2_reranks_the_shortlist_above_the_rest():
    # One query of five: stage 1 ranks 0 > 1 > 2 > 3 > 4 (with truths cleared, the reverse); the
    # shortlist of 3 is {0, 1, 2}.
    s1 = pl.DataFrame({"qid": [0] * 5, "rank_score": [5.0, 4, 3, 2, 1], "rank_score_non_np": [1.0, 2, 3, 4, 5]})
    short = s1.select(shortlist(3))["rank_score"].to_numpy()
    assert short.tolist() == [True, True, True, False, False]
    out = above_stage1(s1, short, np.array([-9.0, 8, 7]), np.array([0.0, 0.5, 0.2]))
    # Stage 2 orders the shortlist, at its own values (`casmi.metric.place` reads their tolerance); the rest follow in
    # stage-1 order.
    assert np.argsort(-out["rank_score"].to_numpy()).tolist() == [1, 2, 0, 3, 4]
    assert out["rank_score"].to_numpy()[short].tolist() == [-9.0, 8, 7]
    assert np.argsort(-out["rank_score_non_np"].to_numpy()).tolist() == [1, 2, 0, 4, 3]


def test_shortlist_view_scores_as_the_whole_table():
    # 60 queries of 2..60 candidates, a shortlist of MAX_RANK, some truths off it (and several per query); one stage-1
    # score far off the shortlist sets the lift, so only the whole table's bound reproduces the values below the
    # shortlist. Stage 2's scores differ within the tie tolerance: the shortlist keeps them as they are.
    rng = np.random.default_rng(0)
    n = rng.integers(2, 61, 60)
    qid = np.repeat(np.arange(60, dtype=np.uint32), n)
    s1 = rng.normal(size=qid.size)
    s1[np.argmin(s1)] = -1e6
    is_true = rng.random(qid.size) < 0.15
    is_true[np.argmin(s1)] = False
    full = pl.DataFrame({"qid": qid, "is_true": is_true, "rank_score": s1,
                         "rank_score_non_np": s1 + rng.normal(size=qid.size), "pc_literature": 3.0,
                         "pc_patents": 1.0, "pc_synonyms": 2}).with_columns(mkey=pl.int_range(pl.len()).cast(pl.String))
    short = full.select(shortlist(MAX_RANK))["rank_score"].to_numpy()
    assert not short[np.argmin(s1)] and (full["is_true"].to_numpy() & ~short).any()
    oof = rng.integers(0, 3, short.sum()) * 1e-12
    oof_non_np = rng.normal(size=short.sum())
    queries = pl.DataFrame({"qid": np.arange(60, dtype=np.uint32), "pool": rng.choice(["np", "pub", "e180"], 60),
                            "cls": rng.choice(["C1", "C2", "C3"], 60), "nn_lib": rng.uniform(0.3, 1.0, 60)})
    whole = above_stage1(full, short, oof, oof_non_np)
    view, view_short, bounds = shortlist_view(full, short)
    part = above_stage1(view, view_short, oof, oof_non_np, bounds)
    keep = short | full["is_true"].to_numpy()
    assert part.equals(whole.filter(keep))
    assert (part["rank_score"].filter(pl.Series(view_short)) == pl.Series(oof)).all()
    assert not above_stage1(view, view_short, oof, oof_non_np).equals(part)  # the view's own lift is smaller
    with pytest.raises(AssertionError, match="finite"):  # a NaN would rank a shortlisted row among the dropped ones
        above_stage1(view, view_short, np.where(np.arange(oof.size) == 0, np.nan, oof), oof_non_np, bounds)
    # Every query's RR exactly, and its rank up to MAX_RANK (beyond, the dropped rows no longer count); the
    # report's sums to rounding (its group order differs).
    assert reciprocal_ranks(part, "rank_score").sort("qid").equals(reciprocal_ranks(whole, "rank_score").sort("qid"))
    ranks = true_ranks(part, "rank_score").join(true_ranks(whole, "rank_score"), on="qid", suffix="_whole")
    assert ranks.height == true_ranks(whole, "rank_score").height
    assert ranks.filter(pl.min_horizontal("rank", "rank_whole") <= MAX_RANK).select((pl.col("rank") == pl.col("rank_whole")).all()).item()
    assert (ranks["rank_whole"] > MAX_RANK).any()
    table, head = report(whole, queries, "rank_score")
    table_v, head_v = report(part, queries, "rank_score")
    assert head_v == pytest.approx(head, rel=1e-12)
    assert_frame_equal(table_v, table, rel_tol=1e-12)
    # A shortlist shorter than MAX_RANK leaves the rows below it in reach: those queries are kept whole.
    short8 = full.select(shortlist(8))["rank_score"].to_numpy()
    view8, view8_short, bounds8 = shortlist_view(full, short8)
    assert view8.height > view.height
    o8, n8 = oof[: short8.sum()], oof_non_np[: short8.sum()]
    assert (reciprocal_ranks(above_stage1(view8, view8_short, o8, n8, bounds8), "rank_score").sort("qid")
            .equals(reciprocal_ranks(above_stage1(full, short8, o8, n8), "rank_score").sort("qid")))


def test_fold_map_splits_by_identity():
    """Without a map the split depends on which queries a table holds: one query fewer moves about half the
    others. A fold map keeps every remaining query's fold, and the default map is the default split."""
    from casmi.rank import fold_table, folds_of, query_folds

    qids = np.arange(100, dtype=np.uint32)
    full = fold_table(qids, 5)
    assert np.array_equal(full["fold"].to_numpy(), query_folds(100, 5))
    kept = qids[:-1]
    assert (query_folds(99, 5) != full["fold"].to_numpy()[:-1]).sum() > 20
    assert np.array_equal(folds_of(kept, full, 5), full["fold"].to_numpy()[:-1])
    with pytest.raises(ValueError, match="missing"):
        folds_of(np.array([100], dtype=np.uint32), full, 5)
    with pytest.raises(ValueError, match="one row per query"):
        folds_of(kept, pl.concat([full, full.head(1)]), 5)
    with pytest.raises(ValueError, match="are not 0..2"):
        folds_of(kept, full, 3)
    with pytest.raises(ValueError, match="are not 0..5"):
        folds_of(kept, full, 6)


def test_fit_oof_follows_the_fold_map():
    """The default map reproduces the unmapped fit exactly; on a subset of the queries, the map's split (not a
    fresh one) decides which booster scores each query."""
    from casmi.rank import fold_table

    cands, queries = _synthetic(n_q=60, n_c=10)
    split = fold_table(np.arange(60, dtype=np.uint32), 3)
    plain, _, _ = fit_oof(cands, queries, folds=3, rounds=10, max_neg=None)
    mapped, _, _ = fit_oof(cands, queries, folds=3, rounds=10, max_neg=None, fold_map=split)
    assert np.array_equal(plain, mapped)
    sub = cands.filter(pl.col("qid") != 0)
    oof, _, boosters = fit_oof(sub, queries, folds=3, rounds=10, max_neg=None, fold_map=split)
    x, names = features(sub)
    own = sub.select("qid").join(split, on="qid", how="left", maintain_order="left")["fold"].to_numpy()
    assert np.allclose(oof, np.choose(own, [b.predict(x.select(names).to_numpy()) for b in boosters]))


def test_ranked_folds_read_the_table_or_its_queries(tmp_path):
    from casmi.rank import fold_table, ranked_folds

    qids = np.repeat(np.arange(10, dtype=np.uint32), 3)
    plain = tmp_path / "plain.parquet"
    pl.DataFrame({"qid": qids, "rank_score": np.zeros(30)}).write_parquet(plain)
    assert_frame_equal(ranked_folds(plain, 5), fold_table(np.arange(10, dtype=np.uint32), 5))
    carried = tmp_path / "carried.parquet"
    pl.DataFrame({"qid": qids, "fold": (qids % 2).astype(np.int8)}).write_parquet(carried)
    assert ranked_folds(carried, 5)["fold"].to_list() == [q % 2 for q in range(10)]
    pl.DataFrame({"qid": [0, 0], "fold": np.array([0, 1], dtype=np.int8)}).write_parquet(bad := tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="more than one fold"):
        ranked_folds(bad, 5)


def test_contenders_keep_a_rival_tied_just_below_the_truth():
    from casmi.rank import contenders

    # Truth 1000: a rival 5e-3 below is within the tolerance (1e-2) and counts as tied; one 1 below does not count.
    cands = pl.DataFrame({"qid": [0, 0, 0], "is_true": [True, False, False], "s": [1000.0, 999.995, 999.0]})
    assert contenders(cands, ["s"])["s"].to_list() == [1000.0, 999.995]
