import numpy as np
import polars as pl

from casmi.chem import metric_key
from casmi.eval.pool import merge_generated
from casmi.eval.report import true_ranks
from casmi.rank import above_stage1, as_non_np, features, fit_oof, named_scores, shortlist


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
        ranks = true_ranks(cands.with_columns(pl.Series("s", oof)), "s")["rank"].to_numpy()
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
    from casmi.rank import predict, save_boosters

    cands, queries = _synthetic(n_q=120)
    oof, _, boosters = fit_oof(cands, queries, folds=3, rounds=20, max_neg=None)
    save_boosters(boosters, tmp_path)
    s = predict(tmp_path, cands.drop("is_true"))
    x, names = features(cands)
    expect = np.mean([b.predict(x.select(names).to_numpy()) for b in boosters], 0)
    assert np.allclose(s, expect)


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
        return float(np.mean(1 / true_ranks(c.with_columns(pl.Series("s", s)), "s")["rank"].to_numpy()))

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
    # Stage 2 orders the shortlist; the rest follow in stage-1 order.
    assert np.argsort(-out["rank_score"].to_numpy()).tolist() == [1, 2, 0, 3, 4]
    assert np.argsort(-out["rank_score_non_np"].to_numpy()).tolist() == [1, 2, 0, 4, 3]
