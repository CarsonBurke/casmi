"""Freeze all nuisance channels while changing individual precision terms."""

import numpy as np
import torch

from scripts.discovery import precision_mechanism as probe


def test_learning_shift_sign_and_noise_alternative():
    measured = torch.tensor([[150.0, 320.0, 470.0]])
    p = torch.tensor([[0.4, 0.3, 0.1, 0.1, 58.0, 65.0, -0.3, 0.4]]).double()
    true, score = probe.outcomes(measured, torch.tensor([[58, 7]]), p)
    assert true[0, 3] > true[0, 1] > true[0, 0]
    assert true[0, 3] > true[0, 2]
    assert (score < true).all()
    assert torch.allclose(score.exp(), true.exp() / (0.6 + 0.4 * true.exp()))


def test_unique_signature_uses_same_strata():
    x = np.zeros((2, 96, 16), np.float32)
    x[:, 0, :10] = [100.0, 150.0, 250.0, 0.1, 10, 0, 6, 1, 0, 1]
    a = np.zeros((2, 96, 4), np.int16)
    a[:, 0, :] = [1, 31, 28, 3]
    b = a.copy()
    b[0, 0, :] = [1, -400, 459, 2]
    ctx = np.zeros((2, 96, 48), np.uint16)
    use = x[:, :, 0] > 0
    distinct = use & (a[:, :, 1] != b[:, :, 1])
    nets = {k: probe.trial.make(k) for k in probe.trial.ARMS}
    block = probe.block(nets, x, ctx, a, b, use, distinct, use)
    stats = probe.summarize([block])["tims_positive_strong"]
    assert stats["n"] == 2 and stats["distinct"] == 1
    assert np.allclose(stats["median"], [0.31, 0.59, 0.28])
    for k in nets:
        arm = stats[k]
        assert arm["mae"] == stats["mae"]
        assert arm["wins"] == [1.0] * 4
        assert len(set(arm["logp"])) == 1
