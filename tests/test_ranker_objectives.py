"""scripts/ranker/objectives.py against LightGBM's own lambdarank and against finite differences."""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ranker"))
import objectives  # noqa: E402


def lists(seed=0, queries=6, size=40):
    rng = np.random.default_rng(seed)
    qids = np.repeat(np.arange(queries), size)
    label = np.zeros(len(qids), np.int32)
    label[np.arange(queries) * size + rng.integers(size, size=queries)] = 1
    keys = np.array([f"K{i:012d}".encode() for i in range(len(qids))], dtype="S14")
    return qids, label, keys, rng.normal(size=len(qids))


def native_step(qids, label, init, weight):
    """-g/h per row from one LightGBM lambdarank tree in which every row is its own leaf."""
    x = np.arange(len(qids), dtype=np.float64)[:, None]
    ds = lgb.Dataset(x, label=label, group=np.bincount(qids), weight=weight, init_score=init)
    p = {"objective": "lambdarank", "lambdarank_truncation_level": objectives.TRUNCATION, "num_leaves": len(qids),
         "min_data_in_leaf": 1, "min_sum_hessian_in_leaf": 0, "lambda_l2": 0, "learning_rate": 1.0,
         "max_bin": len(qids) + 1, "min_data_in_bin": 1, "verbosity": -1, "deterministic": True, "num_threads": 1}
    b = lgb.train(p, ds, num_boost_round=1)
    return b.predict(x, raw_score=True)


def test_key_ndcg_per_row_matches_lightgbm():
    qids, label, keys, init = lists()
    weight = np.repeat(np.linspace(0.5, 2.0, 6), 40)
    meta = objectives.ListMeta.build(qids, label, keys, weight, per_row=True)
    g, h = objectives.key_ndcg(meta)(init, None)
    mine = np.where(h > 0, -g / np.where(h > 0, h, 1), 0.0)
    theirs = native_step(qids, label, init, weight)
    # rows LightGBM left sharing a leaf (no split gained enough) carry their leaf's pooled value: compare the rest
    _, inv, cnt = np.unique(theirs, return_inverse=True, return_counts=True)
    moved = (h > 0) & (cnt[inv] == 1)
    assert moved.sum() > 100
    np.testing.assert_allclose(mine[moved], theirs[moved], rtol=1e-4, atol=1e-6)


def test_softmax_gradient_is_the_cross_entropy_gradient():
    qids, label, keys, s = lists(1, queries=2, size=8)
    meta = objectives.ListMeta.build(qids, label, keys, np.ones(len(qids)))
    g, _ = objectives.key_softmax(meta)(s, None)

    def loss(v):
        out = 0.0
        for q in range(2):
            m = qids == q
            out += np.log(np.exp(v[m]).sum()) - v[m][label[m] == 1][0]
        return out

    eps = 1e-6
    fd = np.array([(loss(s + eps * np.eye(len(s))[i]) - loss(s - eps * np.eye(len(s))[i])) / (2 * eps)
                   for i in range(len(s))])
    np.testing.assert_allclose(g, fd, atol=1e-6)


def test_only_each_keys_best_drawing_gets_gradient():
    qids = np.zeros(6, np.int64)
    label = np.array([1, 1, 0, 0, 0, 0], np.int32)
    keys = np.array([b"T", b"T", b"A", b"A", b"B", b"C"], dtype="S14")
    s = np.array([0.1, 0.5, 0.9, 0.2, 0.0, -0.3])
    for f in (objectives.key_ndcg, objectives.key_mrr, objectives.key_softmax):
        g, _ = f(objectives.ListMeta.build(qids, label, keys, np.ones(6)))(s, None)
        assert g[0] == 0 and g[3] == 0  # the truth's and rival A's weaker drawings
        assert g[1] < 0 and g[2] > 0
