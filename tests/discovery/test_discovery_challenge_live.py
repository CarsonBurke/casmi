import numpy as np
import pytest
import torch

from casmi.inverse import isomer, tower
from scripts.discovery import challenge_live as live
from scripts.discovery import inverse_live


def tiny():
    rng = np.random.default_rng(20261211)
    return inverse_live.Projection(
        np.array([0, 1, 2]),
        np.array([8, 4], np.int32),
        np.ones(2, np.float32),
        rng.integers(0, 256, (3, 1152), np.uint8),
        np.array([0, 2, 1, 1, 2]),
        np.array([0, 0, 1, 1, 1]),
    )


def test_two_independent_towers_match_their_own_native_and_coordinate_scores():
    p = tiny()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261211)
        a = isomer.Isomer("catalogue", hidden=8).eval()
        b = tower.Tower(spectral=12, hidden=8).eval()
    restore = np.array([2, 0, 4, 1, 3])
    got = live.scores({"narrow": a, "wide": b}, p, restore, chunk=2)
    for j, model in enumerate((a, b)):
        ref = inverse_live.score(model, p, chunk=2)[restore]
        np.testing.assert_array_equal(got[j, 0], ref)
        q = model.spectrum(torch.tensor([[8], [4]]), torch.ones(2, 1))[0].detach().numpy()
        x = model.candidate(torch.from_numpy(np.unpackbits(p.bits, axis=1)).float()).detach().numpy()
        product = (q[p.owner] * x[p.drawing])[restore]
        np.testing.assert_allclose(got[j, 1], product[:, :9216].sum(1), atol=2e-5)
        np.testing.assert_allclose(got[j, 2], product[:, 9216:].sum(1), atol=2e-5)


def test_component_guard_rejects_wrong_order_training_and_unshared_prefix():
    p = tiny()
    a = isomer.Isomer("catalogue", hidden=8)
    with pytest.raises(ValueError):
        live.scores({"training": a}, p, np.arange(5))
    with pytest.raises(ValueError):
        live.scores({"duplicate": a.eval()}, p, np.zeros(5, int))
    with pytest.raises(ValueError):
        live.scores({"contrast": isomer.Isomer("contrast", hidden=8).eval()}, p, np.arange(5))
