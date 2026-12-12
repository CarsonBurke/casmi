import pytest
import torch
from torch import nn

from scripts.path_ion_full.train import EPOCHS, PositiveStep, qualify_checkpoint


def test_positive_nll_masks_padding_and_keeps_only_likelihood_gradients():
    class Law(nn.Module):
        readout = None

        def emit(self, values, shape, hits, missing):
            return ({
                "spec_ll": values,
                "explained": values.sigmoid(),
                "edge_overflow": values.new_zeros(()),
                "hit_overflow": values.new_zeros(()),
            }, {"spec_valid": torch.tensor([True, False, True])}, {})

    values = torch.tensor([-2., 1000., -4.], requires_grad=True)
    loss, metrics = PositiveStep(Law(), None, 17, 2)(values, None)
    assert loss.item() == 3
    assert metrics[:2].tolist() == [6, 2]
    assert not metrics.requires_grad
    loss.backward()
    assert values.grad.tolist() == [-.5, 0, -.5]


def test_full_checkpoint_requires_every_exact_complete_epoch():
    config = {
        "objective": "generative-nll", "epochs": EPOCHS, "fixed_steps": EPOCHS * 2,
        "fit_scans": 5, "steps_per_epoch": 2, "epoch_tape": "tape", "guard": "audit",
    }
    finish = {
        "epoch_draws": [5] * EPOCHS, "distinct_scans": 5, "epoch_tape": "tape",
        "guard": "audit", "step": EPOCHS * 2,
    }
    assert qualify_checkpoint(config, finish) == EPOCHS * 2
    for changes in ({"epoch_draws": [5] * (EPOCHS - 1) + [4]}, {"step": 1}, {"epoch_tape": "other"}):
        with pytest.raises(ValueError, match="exact completed corpus coverage"):
            qualify_checkpoint(config, finish | changes)
