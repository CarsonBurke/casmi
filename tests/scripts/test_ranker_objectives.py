"""scripts/ranker/objectives.py against LightGBM's own lambdarank and against finite differences."""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
import objectives  # noqa: E402


def lists(seed=0, queries=6, size=40, extra=0):
    """`queries` lists of `size` rows, one true row each, plus `extra` more true rows in each odd query."""
    rng = np.random.default_rng(seed)
    qids = np.repeat(np.arange(queries), size)
    label = np.zeros(len(qids), np.int32)
    for q in range(queries):
        label[q * size + rng.choice(size, 1 + (extra if q % 2 else 0), replace=False)] = 1
    keys = np.array([f"K{i:012d}".encode() for i in range(len(qids))], dtype="S14")
    return qids, label, keys, rng.normal(size=len(qids))


L2 = 1.0  # a leaf's value is -sum(g) / (sum(h) + L2): checks g's scale, not only g / h


def native_step(qids, label, init, weight):
    """Leaf of each row and leaf values of one LightGBM lambdarank tree grown on the row index."""
    x = np.arange(len(qids), dtype=np.float64)[:, None]
    ds = lgb.Dataset(x, label=label, group=np.bincount(qids), weight=weight, init_score=init)
    p = {"objective": "lambdarank", "lambdarank_truncation_level": objectives.TRUNCATION, "num_leaves": len(qids),
         "min_data_in_leaf": 1, "min_sum_hessian_in_leaf": 1e-12, "lambda_l2": L2, "learning_rate": 1.0,
         "max_bin": len(qids) + 1, "min_data_in_bin": 1, "verbosity": -1, "deterministic": True, "num_threads": 1}
    b = lgb.train(p, ds, num_boost_round=1)
    return b.predict(x, pred_leaf=True)[:, 0], b.predict(x, raw_score=True)


def test_key_ndcg_per_row_matches_lightgbm():
    """Gradients and Hessians against LightGBM's leaf values, -sum(g) / (sum(h) + L2) per leaf: the per-query norm,
    the ideal-DCG scaling and same-label pairs all show (odd queries have three true rows). Weights are large so
    that g dominates L2."""
    qids, label, keys, init = lists(extra=2)
    weight = np.repeat(np.linspace(5.0, 20.0, 6), 40)
    meta = objectives.ListMeta.build(qids, label, keys, weight, per_row=True)
    g, h = objectives.key_ndcg(meta)(init, None)
    leaf, theirs = native_step(qids, label, init, weight)
    n = leaf.max() + 1
    mine = -np.bincount(leaf, g, n) / (np.bincount(leaf, h, n) + L2)
    assert len(np.unique(leaf)) > 10
    np.testing.assert_allclose(mine[leaf], theirs, rtol=1e-4, atol=1e-7)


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
