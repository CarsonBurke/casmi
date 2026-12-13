from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from casmi.pipeline.crossfit import folds


def test_butina_clusters_breaks_long_chain_and_stays_within_fold():
    n = 20
    family_inv = np.arange(n, dtype=np.int64)
    family_size = np.ones(n, dtype=np.int64)
    fold = np.where(np.arange(n) < 10, 0, 1).astype(np.int8)
    a = np.arange(n - 1, dtype=np.int64)
    b = np.arange(1, n, dtype=np.int64)
    clu = folds.butina_clusters(n, family_inv, family_size, fold, a, b)
    assert clu.shape == (n,)
    for c in np.unique(clu):
        members = np.flatnonzero(clu == c)
        assert np.unique(fold[members]).size == 1
        assert members.max() - members.min() <= 2
    assert np.unique(clu).size >= 6


def test_butina_clusters_keeps_atomic_family_together():
    family_inv = np.array([0, 0, 0, 1, 2, 3], dtype=np.int64)
    family_size = np.array([3, 1, 1, 1], dtype=np.int64)
    fold = np.zeros(6, dtype=np.int8)
    a = np.array([2, 3, 4], dtype=np.int64)
    b = np.array([3, 4, 5], dtype=np.int64)
    clu = folds.butina_clusters(6, family_inv, family_size, fold, a, b)
    assert clu[0] == clu[1] == clu[2]


def test_propagate_multi_column_balances_rare_target():
    rng = np.random.default_rng(7)
    n = 200
    a = np.arange(n - 1)
    b = np.arange(1, n)
    g = coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)).tocsr()
    g = g + g.T
    rare = np.zeros(n, np.float64)
    rare[rng.choice(n, 25, replace=False)] = 1.0
    w = np.column_stack([rare, np.ones(n, np.float64)])
    part = folds.propagate(g, w, 5, seed=0, balance=(5.0, 2.0))
    rare_counts = [int(rare[part == k].sum()) for k in range(5)]
    tot_counts = [int((part == k).sum()) for k in range(5)]
    assert max(rare_counts) - min(rare_counts) <= 2
    assert max(tot_counts) - min(tot_counts) <= 10


def test_cluster_se_comparison_flags_anti_conservative_cut_and_passes_clean_clusters():
    rng = np.random.default_rng(20261212)
    n_groups = 80
    group_size = 4
    n = n_groups * group_size
    mol_ids = np.arange(n, dtype=np.int64)
    true_clu = np.repeat(np.arange(n_groups, dtype=np.int64), group_size)
    signal = np.repeat(rng.normal(0.0, 0.25, n_groups), group_size) + rng.normal(0.0, 0.02, n)
    ea, eb = [], []
    for g in range(n_groups):
        base = g * group_size
        for i in range(group_size):
            for j in range(i + 1, group_size):
                ea.append(base + i)
                eb.append(base + j)
    ea_arr, eb_arr = np.array(ea, np.int64), np.array(eb, np.int64)
    clean = folds.cluster_se_comparison(mol_ids, signal, true_clu, ea_arr, eb_arr)
    assert abs(clean["se_gap"]) < 0.005
    broken = folds.cluster_se_comparison(mol_ids, signal, mol_ids, ea_arr, eb_arr)
    assert broken["se_gap"] > 0.01


def test_compute_nearest_matches_brute_force():
    rng = np.random.default_rng(42)
    n = 120
    for width in (4, 32):
        bits = rng.integers(0, 2**63, size=(n, width), dtype=np.uint64)
        bits[0] = 0
        bits[1] = bits[2]
        fold = rng.integers(0, 5, size=n, dtype=np.int8)
        buffer = rng.integers(0, 32, size=n, dtype=np.uint8)
        out, fit = folds.compute_nearest(bits, fold, buffer)
        cnt = np.bitwise_count(bits).sum(axis=1).astype(np.int64)
        exp_out = np.zeros(n)
        exp_fit = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if fold[j] == fold[i]:
                    continue
                both = int(np.bitwise_count(bits[i] & bits[j]).sum())
                t = both / max(int(cnt[i] + cnt[j] - both), 1)
                exp_out[i] = max(exp_out[i], t)
                if ((int(buffer[j]) >> int(fold[i])) & 1) == 0:
                    exp_fit[i] = max(exp_fit[i], t)
        assert np.allclose(out, exp_out, atol=1e-12)
        assert np.allclose(fit, exp_fit, atol=1e-12)
