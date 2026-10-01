import numpy as np
import polars as pl

from casmi.eval.report import true_ranks
from casmi.rank import features, fit_oof, merge_generated


def _synthetic(n_q: int = 300, n_c: int = 40, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        true = rng.integers(n_c)
        for c in range(n_c):
            is_true = bool(c == true)
            rows.append({
                "qid": q, "key": f"K{c:03d}", "formula": f"C{10 + c % 3}H12O2", "query_mass": 200.0, "mono": 200.0,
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
    oof, _ = fit_oof(cands, queries, folds=3, rounds=50)
    ranks = true_ranks(cands.with_columns(pl.Series("s", oof)), "s")["rank"].to_numpy()
    random_mrr = np.mean(1 / np.arange(1, 41))
    assert np.mean(1 / ranks) > 2 * random_mrr


def test_merge_generated_marks_and_adds():
    cands = pl.DataFrame({
        "qid": [0, 0], "key": ["A", "B"], "smiles": ["CCO", "OCC"], "formula": ["C2H6O"] * 2, "mono": [46.04] * 2,
        "query_mass": [46.04] * 2, "in_pubchem": [True, True], "in_coconut": [False, False], "in_lotus": [False, False],
        "in_library": [False, False], "n_ik14": [1, 1], "pc_n_cids": [1, 1], "pc_literature": [0, 0],
        "pc_patents": [0, 0], "pc_synonyms": [0, 0], "is_true": [False, False],
    })
    gen = pl.DataFrame({
        "qid": [0, 0], "smiles": ["COC", "CCO"], "formula": ["C2H6O"] * 2, "mono": [46.04] * 2,
        "edit_name": ["attach:methyl", "move:hydroxyl"], "seed_np_likeness": [0.0, 0.0], "seed_organisms": [1, 2],
        "seed_literature": [0, 0], "n_routes": [1, 1],
    })
    keys = pl.DataFrame({"smiles": ["COC", "CCO"], "key": ["C", "A"]})
    out = merge_generated(cands, gen, keys, pl.DataFrame({"qid": [0], "true_key": ["C"]}))
    assert out["key"].to_list() == ["A", "B", "C"]
    assert out["generated"].to_list() == [True, False, True]
    assert out["is_true"].to_list() == [False, False, True]
    assert out.filter(pl.col("key") == "C")["query_mass"].item() == 46.04
    assert out.filter(pl.col("key") == "C")["edit_kind"].item() == "attach"
