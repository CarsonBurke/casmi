import numpy as np
import polars as pl

from casmi.chem import metric_key
from casmi.eval.pool import merge_generated
from casmi.eval.report import true_ranks
from casmi.rank import features, fit_oof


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
    queries = pl.DataFrame({"qid": np.arange(n_q), "pool": "pub", "cls": rng.choice(["C1", "C2", "C3"], n_q)})
    return pl.DataFrame(rows).with_columns(pl.col("qid").cast(pl.UInt32)), queries.with_columns(pl.col("qid").cast(pl.UInt32))


def test_features_relative_to_query():
    cands, _ = _synthetic(n_q=3, n_c=5)
    x, names = features(cands)
    assert x.height == cands.height
    gap = x["inv_mean_gap"].to_numpy()
    assert (gap <= 0).all()
    assert (x.group_by("qid").agg(pl.col("inv_mean_gap").max())["inv_mean_gap"] == 0).all()
    assert "formula_isomers" in names


def test_ranker_learns_informative_score():
    cands, queries = _synthetic()
    random_mrr = np.mean(1 / np.arange(1, 41))
    for max_neg in (None, 5):  # negative subsampling for training still scores every candidate
        oof, _ = fit_oof(cands, queries, folds=3, rounds=50, max_neg=max_neg)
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
    oof, boosters = fit_oof(cands, queries, folds=3, rounds=20, max_neg=None)
    save_boosters(boosters, tmp_path)
    s = predict(tmp_path, cands.drop("is_true"))
    x, names = features(cands)
    expect = np.mean([b.predict(x.select(names).to_numpy()) for b in boosters], 0)
    assert np.allclose(s, expect)
