"""The ranker's fast paths against the straightforward computations they replace, bitwise."""

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from casmi.eval.report import prior_score, query_weights, reciprocal_ranks, true_ranks, truth_popularity
from casmi.rank import (
    CATEGORICAL,
    NON_NP_QID,
    PARAMS,
    aligned,
    as_non_np,
    clear_np,
    contenders,
    feature_blocks,
    features,
    fit_oof,
    member_truth_queries,
    np_features,
    read_rows,
)


def _pool(n_q: int = 120, n_c: int = 40, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Candidates with every kind of evidence the features read: NP-database annotations on member and
    non-member truths, generated isomers, a few formulas per query, two models' scores with ties and gaps."""
    rng = np.random.default_rng(seed)
    n = n_q * n_c
    qid = np.repeat(np.arange(n_q), n_c)
    is_true = np.zeros(n, bool)
    is_true[np.arange(n_q) * n_c + rng.integers(n_c, size=n_q)] = True
    is_true[np.arange(0, n_q, 7) * n_c + n_c - 1] = True  # some queries have a second (tautomeric) true row
    member = rng.random(n) < np.where(is_true, 0.8, 0.3)
    generated = rng.random(n) < 0.4

    def maybe(x: np.ndarray, p: float) -> pl.Series:
        return pl.Series(x).scatter(np.flatnonzero(rng.random(n) < p), None)

    cands = pl.DataFrame({
        "qid": qid.astype(np.uint32), "ik14": [f"K{c:03d}" for c in np.tile(np.arange(n_c), n_q)],
        "formula": [f"C{10 + f}H12O2" for f in rng.integers(4, size=n)], "mono": 200.0 + rng.normal(0, 1e-3, n),
        "query_mass": 200.0, "pc_literature": rng.poisson(3, n).astype(float), "pc_patents": rng.poisson(1, n).astype(float),
        "pc_synonyms": rng.poisson(2, n), "pc_n_cids": 1, "in_pubchem": rng.random(n) < 0.95,
        "in_coconut": member & (rng.random(n) < 0.7), "in_lotus": member & (rng.random(n) < 0.6), "in_library": rng.random(n) < 0.05,
        "np_likeness": maybe(rng.normal(size=n), 0.3), "coconut_organisms": maybe(rng.poisson(2, n), 0.5),
        "lotus_organisms": maybe(rng.poisson(1, n), 0.5),
        "np_pathway": [None if rng.random() < 0.4 else "Alkaloids|Terpenoids" if rng.random() < 0.3 else "Polyketides" for _ in range(n)],
        "generated": generated, "n_routes": np.where(generated, rng.integers(1, 4, n), 0).astype(np.uint32),
        "edit_kind": [rng.choice(["attach", "detach", "redox", "move"]) if g else None for g in generated],
        "seed_np_likeness": maybe(rng.normal(size=n), 0.5), "seed_organisms": maybe(rng.poisson(2, n), 0.5),
        "seed_literature": maybe(rng.poisson(2, n).astype(float), 0.5), "is_true": is_true,
        "inv_mean": np.round(rng.normal(size=n) + 2 * is_true, 1),  # rounded: ties
        "joint_mean": maybe(rng.normal(size=n) + is_true, 0.05).cast(pl.Float32).scatter([3, 9], float("nan")),
    })
    queries = pl.DataFrame({"qid": np.arange(n_q, dtype=np.uint32), "pool": rng.choice(["np", "pub", "e180"], n_q),
                            "cls": rng.choice(["C1", "C2", "C3"], n_q), "nn_lib": rng.uniform(0.3, 1.0, n_q)})
    return cands.with_columns(mkey=pl.col("ik14")), queries


def test_np_features_are_those_clearing_changes():
    cands, _ = _pool()
    assert set(np_features(cands)) == {
        "log_coconut_organisms", "log_lotus_organisms", "log_seed_organisms", "log_seed_literature", "in_coconut",
        "in_lotus", "generated", "np_likeness", "seed_np_likeness", "n_routes", "formula_np", "edit_kind",
        *(f"pathway_{i}" for i in range(7))}
    x, names = features(cands)
    changed = [n for n in names if not x[n].equals(features(as_non_np(cands))[0][n])]
    assert set(changed) <= set(np_features(cands)) and "formula_np" in changed


def _bits(x: np.ndarray) -> bytes:
    return np.ascontiguousarray(x).tobytes()


def test_feature_blocks_and_clearing_match_whole_table():
    """Blocked features equal those of the whole table, and `clear_np` equals recomputing the features of
    the cleared queries."""
    cands, _ = _pool()
    x, names = features(cands)
    member = np.isin(cands["qid"].to_numpy(), member_truth_queries(cands))
    cleared = features(as_non_np(cands))[0].select(names).to_numpy()
    whole = x.select(names).to_numpy()
    expect = np.where(member[:, None], cleared, whole)
    seen = np.zeros(cands.height, bool)
    for rows, block, m in feature_blocks(cands, names, size=300):
        assert _bits(m) == _bits(whole[rows])
        changed = clear_np(block, m, member[rows], names, np_features(cands))
        assert _bits(m) == _bits(expect[rows])
        kept = np.setdiff1d(np.arange(len(rows)), changed)
        assert _bits(m[kept]) == _bits(whole[rows][kept])
        seen[rows] = True
    assert seen.all()


def _fit_oof_reference(cands, queries, folds, rounds, max_neg, non_np_share, hard_neg, hard_by, drop, seed=0):
    """`fit_oof` computed directly: features of whole queries recomputed for each use, the cleared copies'
    from `as_non_np` of their queries, the folds trained one after another on all threads."""
    params = {**PARAMS, "seed": seed}
    names = [n for n in features(cands.head(0))[1] if n not in drop]
    qids = cands["qid"].to_numpy()
    label = cands["is_true"].cast(pl.Int32).to_numpy()
    w = dict(query_weights(queries, truth_popularity(cands), pools={"np": 1.0, "pub": 1.0}).iter_rows())
    uq = np.unique(qids)
    fold_of = dict(zip(uq, np.random.default_rng(seed).permutation(len(uq)) % folds, strict=True))
    fold = np.vectorize(fold_of.get)(qids)
    keep = np.isin(qids, np.unique(qids[label == 1])) & np.isin(qids, np.fromiter(w, np.int64))
    if max_neg is not None:
        r = np.random.default_rng(seed).random(len(qids))
        neg_rank = pl.DataFrame({"q": qids, "r": r}).select(pl.col("r").rank("ordinal").over("q"))["r"].to_numpy()
        sampled = neg_rank <= max_neg
        if hard_neg:
            sampled |= cands.select(pl.col(hard_by).rank("ordinal", descending=True).over("qid"))[hard_by].to_numpy() <= hard_neg
        keep &= (label == 1) | sampled

    def feats(q: np.ndarray, non_np: bool = False) -> tuple[np.ndarray, np.ndarray]:
        sel = np.isin(qids, q)
        sub = cands.filter(pl.Series(sel))
        return np.flatnonzero(sel), features(as_non_np(sub) if non_np else sub)[0].select(names).to_numpy()

    rows, m = feats(qids[keep])
    train_rows, x = rows[keep[rows]], m[keep[rows]]
    members = member_truth_queries(cands)
    trained = members[np.isin(members, np.fromiter(w, np.int64))] if non_np_share > 0 else members[:0]
    rows, m = feats(trained, non_np=True)
    aug_rows, aug_x = rows[keep[rows]], m[keep[rows]]
    for q in trained:
        w[int(q) + NON_NP_QID] = non_np_share * w[q]
        w[q] *= 1 - non_np_share
    boosters = []
    for f in range(folds):
        tr, aug = fold[train_rows] != f, fold[aug_rows] != f
        q = np.concatenate([qids[train_rows[tr]].astype(np.int64), qids[aug_rows[aug]].astype(np.int64) + NON_NP_QID])
        d = lgb.Dataset(np.concatenate([x[tr], aug_x[aug]]), label=np.concatenate([label[train_rows[tr]], label[aug_rows[aug]]]),
                        group=np.unique(q, return_counts=True)[1], weight=np.array([w[i] for i in q]), feature_name=names,
                        categorical_feature=[c for c in CATEGORICAL if c in names])
        boosters.append(lgb.train(params, d, num_boost_round=rounds))
    oof = np.full(len(cands), -np.inf)
    rows, m = feats(uq)
    for f in range(folds):
        oof[rows[fold[rows] == f]] = boosters[f].predict(m[fold[rows] == f])
    oof_non_np = oof.copy()
    rows, m = feats(members, non_np=True)
    for f in range(folds):
        oof_non_np[rows[fold[rows] == f]] = boosters[f].predict(m[fold[rows] == f])
    return oof, oof_non_np, boosters


def _trees(b: lgb.Booster) -> str:
    s = b.model_to_string()
    return s[:s.index("parameters:")]


@pytest.mark.parametrize("max_neg, non_np_share, hard_neg, drop_np", [(None, 0.0, 0, False), (12, 0.22, 5, False),
                                                                     (12, 0.22, 5, True)])
def test_fit_oof_matches_reference(max_neg, non_np_share, hard_neg, drop_np):
    cands, queries = _pool()
    drop = tuple(np_features(cands)) if drop_np else ()
    kw = dict(folds=3, rounds=20, max_neg=max_neg, non_np_share=non_np_share, hard_neg=hard_neg, hard_by="joint_mean")
    oof, oof_non_np, boosters = fit_oof(cands, queries, pools={"np": 1.0, "pub": 1.0}, drop=drop, **kw)
    ref, ref_non_np, ref_boosters = _fit_oof_reference(cands, queries, drop=drop, **kw)
    assert oof.tobytes() == ref.tobytes() and oof_non_np.tobytes() == ref_non_np.tobytes()
    assert (oof_non_np != oof).any() != drop_np
    assert [_trees(b) for b in boosters] == [_trees(b) for b in ref_boosters]


def test_aligned_scores_stack_like_the_join():
    cands, _ = _pool(n_q=5, n_c=6)
    scores = cands.select("qid", "ik14", (pl.col("inv_mean") * 2).alias("xe_mean"))
    for s in (scores, scores.sample(fraction=1.0, shuffle=True, seed=0), scores.head(17)):
        expect = cands.join(s, on=["qid", "ik14"], how="left").sort("qid", "ik14")
        assert aligned(cands, s).equals(expect)
        assert aligned(expect, s).equals(expect.join(s, on=["qid", "ik14"], how="left"))  # a column twice


def test_read_rows_gathers_positions(tmp_path):
    cands, _ = _pool(n_q=30, n_c=50)
    cands.write_parquet(tmp_path / "pool.parquet", row_group_size=97)
    rows = np.sort(np.random.default_rng(0).choice(cands.height, 400, replace=False))
    cols = ["qid", "ik14", "inv_mean"]
    for span in (1, 97, 300, 1 << 20):  # one group per read, group-sized, several groups, the whole table
        assert read_rows(tmp_path / "pool.parquet", cols, rows, span=span).equals(cands.select(cols)[rows])
    shuffled = np.r_[rows[::-1], rows[:5]]  # positions are read in file order, each once
    assert read_rows(tmp_path / "pool.parquet", cols, shuffled, span=97).equals(cands.select(cols)[rows])
    edges = np.array([0, 96, 97, 193, 194, cands.height - 1])
    assert read_rows(tmp_path / "pool.parquet", cols, edges, span=1).equals(cands.select(cols)[edges])
    assert read_rows(tmp_path / "pool.parquet", cols, np.zeros(0, np.int64)).equals(cands.select(cols).head(0))
    with pytest.raises(IndexError):
        read_rows(tmp_path / "pool.parquet", cols, np.array([cands.height]))


def test_contenders_keep_the_metrics():
    """`report`, `headlines` and `bootstrap` read a candidate table only through these."""
    cands, _ = _pool()
    rng = np.random.default_rng(0)
    cands = cands.with_columns(prior_score().alias("prior"), pl.Series("rank_score", np.round(rng.normal(size=cands.height), 1)),
                               pl.Series("rank_score_non_np", rng.normal(size=cands.height)))
    few = contenders(cands, ["prior", "rank_score", "rank_score_non_np"])
    assert few.height < cands.height
    for f in (truth_popularity, *(lambda c, s=s: true_ranks(c, s) for s in ("prior", "rank_score", "rank_score_non_np")),
              lambda c: reciprocal_ranks(c, "rank_score")):
        assert f(few).sort("qid").equals(f(cands).sort("qid"))


def test_cached_datasets_train_the_same_boosters(tmp_path):
    """Fits through the Dataset cache equal the uncached fit bitwise, and a refit that differs only in weights reuses
    every stored set (and equals its own uncached fit)."""
    from casmi.rank import fit_boosters

    cands, queries = _pool()
    cache = tmp_path / "sets"
    kw = dict(folds=3, rounds=15, max_neg=None, non_np_share=0.3)
    x = features(cands)[0].select(fit_boosters(cands, queries, rounds=1, folds=3, max_neg=None)[0].feature_name())
    x = x.to_numpy()
    for pools in ({"np": 1.0, "pub": 1.0}, {"np": 1.0, "pub": 0.3}):
        plain = fit_boosters(cands, queries, pools=pools, **kw)
        first = sorted(cache.glob("*.bin")) if cache.exists() else []
        cached = fit_boosters(cands, queries, pools=pools, dataset_cache=cache, **kw)
        stored = sorted(cache.glob("*.bin"))
        assert len(stored) == 3 and (not first or stored == first)
        for a, b in zip(plain, cached, strict=True):
            assert np.array_equal(a.predict(x), b.predict(x))


def test_predict_ladder_matches_separate_predictions():
    from casmi.rank import fit_boosters, predict_ladder

    cands, queries = _pool()
    (b, *_) = fit_boosters(cands, queries, folds=3, rounds=30, max_neg=None)
    x = features(cands)[0].select(b.feature_name()).to_numpy()
    ladder = [5, 12, 30]
    out = predict_ladder(b, x, ladder)
    assert out.shape == (3, len(x))
    for j, k in enumerate(ladder):
        assert np.allclose(out[j], b.predict(x, num_iteration=k, raw_score=True), rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        predict_ladder(b, x, [12, 5])


def test_device_params():
    from casmi.rank import device_params

    assert device_params(PARAMS, "cpu") is PARAMS
    assert device_params(PARAMS, "cuda")["device_type"] == "cuda"
    with pytest.raises(ValueError, match="monotone"):
        device_params({**PARAMS, "monotone_constraints": [0, 1]}, "cuda")
    with pytest.raises(ValueError):
        device_params(PARAMS, "gpu")


@pytest.mark.gpu
def test_gpu_scoring_equals_lightgbms(tmp_path):
    """score_oof and predict on the GPU (`casmi.forest`) give LightGBM's CPU scores bit for bit."""
    from casmi import rank

    cands, queries = _pool()
    boosters = rank.fit_boosters(cands, queries, folds=3, rounds=30, max_neg=None, non_np_share=0.3)
    cands = cands.sort("qid")
    for a, b in zip(rank.score_oof(cands, boosters), rank.score_oof(cands, boosters, device="cuda"), strict=True):
        np.testing.assert_array_equal(a, b)
    rank.save_boosters(boosters, tmp_path / "model", {"test": True})
    held = np.random.default_rng(1).integers(-1, 3, cands.height)
    for h in (None, held):
        np.testing.assert_array_equal(rank.predict(tmp_path / "model", cands, h),
                                      rank.predict(tmp_path / "model", cands, h, device="cuda"))


def test_scoring_refuses_an_unknown_device():
    from casmi import rank

    cands, queries = _pool(n_q=20)
    boosters = rank.fit_boosters(cands, queries, folds=2, rounds=2, max_neg=None)
    with pytest.raises(ValueError, match="device"):
        rank.score_oof(cands.sort("qid"), boosters, device="gpu")
