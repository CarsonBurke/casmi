import numpy as np
import torch

from scripts.discovery import valence_indexed_fit as model


def test_masked_conditional_newton_matches_derivatives():
    x = np.arange(24, dtype=np.float32).reshape(6, 4) / 10
    z, base = model.prepare(
        x,
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32),
        np.array([[0, 1, 1], [0, 0, 0]]),
        np.array([1, 2]),
        np.arange(6).reshape(2, 3),
        "cpu",
    )
    assert not base[0, 0].isfinite() and not z[[0, 1, 5]].any()
    beta = torch.tensor([0.1, 0.5, 0.7, -0.4], dtype=torch.float64)

    def objective(w):
        return (base.double() + (z.double() @ w).reshape_as(base)).logsumexp(
            1
        ).sum() + 0.5 * model.PENALTY * (w @ w)

    loss, g, h = model.geometry(z, base, beta)
    assert torch.allclose(loss, objective(beta))
    assert torch.allclose(g, torch.autograd.functional.jacobian(objective, beta), atol=1e-6)
    assert torch.allclose(h, torch.autograd.functional.hessian(objective, beta), atol=1e-6)
    _, summary = model.fit(z, base)
    assert summary["loss"] < summary["initial"]
