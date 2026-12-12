import numpy as np
import pytest

from casmi.gate import model


def toy(seed: int = 0) -> model.Lists:
    rng = np.random.default_rng(seed)
    n = 7
    n_cat = rng.integers(0, 6, n)
    n_cat[0] = 0  # a query without catalogue rows
    n_w = rng.integers(0, 4, n)
    n_w[1] = 0  # a query without writes
    cat_q = np.repeat(np.arange(n), n_cat)
    w_q = np.repeat(np.arange(n), n_w)
    cat_y = np.zeros(len(cat_q), bool)
    w_y = np.zeros(len(w_q), bool)
    # query 2: the truth twice in its catalogue (aliases); query 3: in a write; query 4: in both channels; others: none
    for q, arr, ys, k in ((2, cat_q, cat_y, 2), (3, w_q, w_y, 1), (4, cat_q, cat_y, 1), (4, w_q, w_y, 1)):
        idx = np.flatnonzero(arr == q)[:k]
        ys[idx] = True
    return model.Lists(rng.normal(size=(len(cat_q), 2)), cat_q, cat_y, rng.normal(size=(len(w_q), 3)), w_q, w_y,
                       rng.normal(size=(n, 4)))


def test_gradient_matches_finite_differences():
    lists = toy()
    v = np.random.default_rng(1).normal(size=2 + 3 + 4 + 4 + 2)
    l2 = np.full(len(v), 0.05)
    _, grad = model.objective(v, lists, l2)
    eps = 1e-6
    numeric = np.array([(model.objective(v + eps * e, lists, l2)[0] - model.objective(v - eps * e, lists, l2)[0]) / (2 * eps)
                        for e in np.eye(len(v))])
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-8)


def test_probabilities_normalise_and_nll_counts_aliases():
    lists = toy()
    p = model.Params.unpack(np.random.default_rng(2).normal(size=15), 2, 3, 4)
    lp = model.log_probs(p, lists)
    total = np.bincount(lists.cat_q, np.exp(lp.cat), lists.n) + np.bincount(lists.w_q, np.exp(lp.w), lists.n)
    np.testing.assert_allclose(total + np.exp(lp.null), 1.0)
    nll = model.query_nll(p, lists)
    q2 = lists.cat_y & (lists.cat_q == 2)
    assert nll[2] == pytest.approx(-np.log(np.exp(lp.cat[q2]).sum()))
    assert nll[0] == pytest.approx(-lp.null[0])  # no truth item: the null outcome is the target
    gate = lp.absent()
    np.testing.assert_allclose(gate, 1 - np.bincount(lists.cat_q, np.exp(lp.cat), lists.n))


def test_fit_keeps_catalogue_order_monotone():
    lists = toy(3)
    p, info = model.fit(lists, 1e-2)
    assert info["grad_inf"] < 1e-4
    assert p.theta_c[0] >= 0 and p.theta_c[1] <= 0
