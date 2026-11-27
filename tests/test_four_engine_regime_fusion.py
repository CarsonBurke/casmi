import numpy as np
import polars as pl
import pytest
from scipy.stats import spearmanr

from scripts.four_engine_regime.fusion import (
    ENGINES, REGIMES, WEIGHTS, Policy, Slate, SwapGuard, fit, grid_reads, physical_train_mask, rho_grid, row_scores,
)


def test_physical_train_mask_removes_all_observed_swap_crossings():
    right = pl.DataFrame({"spectra": [[1, 2], [3], [4], [5], [6, 7]]})
    swap = pl.DataFrame({"spectra": [[3], [1, 2], [6, 7], [4], [3]]})
    train = physical_train_mask(right, swap, np.array([True, False, False, False, False]))
    assert train.tolist() == [False, False, True, True, False]


def make_slate(values):
    w = np.asarray(values)
    cols = dict(qid=[0] * 5, ik14=["a1", "a2", "b", "c", "d"], key=["a", "a", "b", "c", "d"],
                is_true=[True, True, False, False, False])
    return Slate(pl.DataFrame(cols | dict(zip(ENGINES, w.T, strict=True))), pl.DataFrame({"qid": [0]}))


def test_sparse_arms_and_combined_drawing_maximum():
    slate = make_slate([[4, -4, np.nan, np.nan], [-4, 4, np.nan, np.nan], [1, 1, np.nan, np.nan],
                        [-1, -1, np.nan, np.nan], [np.nan, np.nan, 8, np.nan]])
    mixed = np.flatnonzero(np.all(WEIGHTS == [.5, .5, 0., 0.], axis=1))[0]
    scores = row_scores(slate, slate.raw.clip(-10, 10).copy(), np.array([mixed]))
    # Real callers neutralize absent scores during normalization.
    assert np.isnan(scores[-1])
    z = np.nan_to_num(slate.raw)
    scores = row_scores(slate, z, np.array([mixed]))
    assert slate.keyed(scores).tolist() == [0., 1., -1., -np.inf]
    assert slate.layout.rr(scores).tolist() == [.5]
    rr, _ = grid_reads(slate, z)
    assert rr[mixed, 0] == .5


def test_rho_uses_different_right_and_swap_choices_and_exact_finite_intersection():
    slate = make_slate(np.zeros((5, 4)))
    right = np.array([[4., 2., 3., 1.], [1., 2., np.nan, 3.]])
    swap = np.array([[1., 2., 3., 4.], [3., np.nan, 2., 1.]])
    rho = rho_grid(slate, slate, right, swap)
    for i in range(2):
        for j in range(2):
            mask = np.isfinite(right[i]) & np.isfinite(swap[j])
            assert rho[i, j, 0] == pytest.approx(spearmanr(right[i, mask], swap[j, mask]).statistic)
    guard = SwapGuard(np.array([[.05], [.15]]), rho, np.ones((1, 1), dtype=bool))
    assert guard.read(np.array([0]), np.array([1]), np.array([True]))["perm_mrr"] == .15


def test_family_fit_only_reads_train_objective_and_regime():
    n = 64
    train = np.arange(n) < 48
    flags = np.zeros((n, len(REGIMES)), dtype=bool)
    flags[:16, 0] = True
    rr = np.zeros((len(WEIGHTS), n))
    rr[0, :16] = .5
    rr[0, 16:48] = 1.
    rr[1, :16] = 1.
    rr[1, 16:48] = .25
    choice = fit(rr, flags, np.arange(n), train, None)[:2]
    assert choice == (Policy(0), Policy(0, 0, 1))
    rr[:, ~train] = 1000
    flags[~train] = True
    assert fit(rr, flags, np.arange(n), train, None)[:2] == choice
