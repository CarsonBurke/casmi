import numpy as np
import pytest
import torch

from casmi.setrank_decision import Posterior, portfolio
from scripts.setrank.fit_cv import Training, load_transfer, standardization, training_plans
from scripts.setrank.read_cv import calibration_rows, preserve_c3


def toy_pack(path, **replace):
    pack = {
        "readers": np.ones((10, 3, 2), np.float32),
        "candidates": np.zeros((10, 3, 1), np.float32),
        "spectrum": np.zeros((10, 1), np.float32),
        "formula": np.tile([0, 0, -1], (10, 1)),
        "similarity": np.zeros((10, 3, 3), np.uint8),
        "relations": np.zeros((10, 3, 3), np.uint8),
        "target": np.repeat([0, -1], 5),
        "folds": np.tile(np.arange(5), 2),
        "fit_valid": np.ones((5, 10, 3), bool),
        "reader_names": np.array(["first", "second"]),
        "candidate_names": np.array(["candidate"]),
        "spectrum_names": np.array(["spectrum"]),
    }
    np.savez(path, **(pack | replace))


def test_fixed_batches_cover_each_fit_query_once_and_leave_calibration_held(tmp_path):
    train = tmp_path / "train.npz"
    toy_pack(train)
    fit = Training.load(train)
    for outer, (rows, live) in enumerate(training_plans(fit, epochs=3, batch_size=4)):
        assert rows.shape == live.shape == (6, 4)
        wanted = np.flatnonzero((fit.folds != outer) & (fit.folds != (outer + 1) % 5))
        for start in range(0, 6, 2):
            assert np.array_equal(np.sort(rows[start:start + 2][live[start:start + 2]]), wanted)


def test_fit_mask_must_not_drop_a_known_fit_truth(tmp_path):
    train = tmp_path / "train.npz"
    mask = np.ones((5, 10, 3), bool)
    # Row 0 is test for fold 0, and shape preservation never overwrites its targets.
    mask[0, 0, 0] = False
    toy_pack(train, fit_valid=mask)
    assert Training.load(train).target[0] == 0
    mask[1, 0, 0] = False
    toy_pack(train, fit_valid=mask)
    with pytest.raises(ValueError, match="masks a fit truth"):
        Training.load(train)


def test_transfer_needs_exact_channel_order(tmp_path):
    train = tmp_path / "train.npz"
    transfer = tmp_path / "transfer.npz"
    toy_pack(train)
    toy_pack(transfer, reader_names=np.array(["second", "first"]))
    with pytest.raises(ValueError, match="identical ordered feature names"):
        load_transfer(transfer, Training.load(train).panel)


def test_reader_scaling_ignores_padded_vetoed_and_nonfinite_values():
    reads = torch.tensor([
        [[1., torch.nan], [10000., torch.nan], [3., torch.nan]],
        [[3., torch.nan], [1., torch.nan], [10000., torch.nan]],
    ])
    visible = torch.tensor([[True, False, True], [True, True, False]])
    center, scale = standardization(reads, visible)
    torch.testing.assert_close(center, torch.tensor([2., 0.]))
    torch.testing.assert_close(scale, torch.tensor([1., 1.]))


def test_class_portfolio_preserves_spectral_c3_positions_and_reorders_other_candidates():
    distribution = Posterior(
        ("a", "b", "c", "d", "e"), ("C1", "C2", "C3", "C2", "C3"),
        np.arange(5), np.array([.30, .21, .10, .25, .09]), .05,
    )
    spectral = np.array([.15, .24, .28, .12, .20])
    np.testing.assert_array_equal(portfolio(distribution), [0, 3, 1, 2, 4])
    np.testing.assert_array_equal(preserve_c3(distribution, spectral), [2, 0, 4, 3, 1])


def test_calibration_drops_entire_slates_containing_outer_or_external_truth():
    folds = np.array([0, 1, 1, 1, 1, 2, 3, 4])
    truths = np.array(["outer", "a", "b", "c", "d", "e", "f", "g"])
    keys = np.column_stack([truths, ["", "outer", "external", "", "e", "", "", ""]])
    np.testing.assert_array_equal(calibration_rows(folds, keys, truths, np.array(["external"]), 0), [3, 4])
