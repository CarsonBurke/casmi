"""Arbitrary nonzero biases, independent fit mean, and true paired cancellation."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from casmi.inverse.isomer import Isomer
from scripts.discovery import isomer_weights as lab


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38057)
        model = Isomer("catalogue", width=16, hidden=8, channels=(4, 4, 4, 4)).eval().requires_grad_(False)
    model.structure[-1].bias.copy_(torch.arange(8) * 0.1)
    model.structure[-1].weight.copy_(0.5 + torch.arange(8) * 0.05)
    model.log_odds.weight[:, 0] = 0
    obs = np.random.default_rng(5).random((8, 16)).astype(np.float32)
    obs[obs < 0.35] = 0
    x = csr_matrix(obs)
    packed = np.arange(1, 17, dtype=np.uint8).reshape(8, 2)
    signal, _ = lab.project(x, model.mass.numpy())
    return model, x, signal, packed


def test_low_rank_score_matches_original_query_and_candidate():
    m, x, signal, packed = fixture()
    q = lab.query(m, signal, lab.basis(m))
    d = lab.drawings(m, packed)
    ix = torch.arange(16).repeat(8, 1)
    native = m.spectrum(ix, torch.tensor(x.toarray()))[0]
    structure = m.candidate(torch.from_numpy(np.unpackbits(packed, axis=1)).float())
    torch.testing.assert_close(
        q.dual @ d.dual.T + q.latent @ d.latent.T, native @ structure.T, rtol=1e-5, atol=1e-5
    )
    full = F.normalize(native[:, :16])
    torch.testing.assert_close(q.explicit @ q.explicit.T, full @ full.T, rtol=1e-5, atol=1e-5)
    a, b = np.triu_indices(8, 1)
    values = sum(lab.branch(q, d, a, b))
    check = lab.parity(m, x, packed, a, b, values)
    assert check["max_margin_error"] < 1e-4 and not check["assignment_flips"]


def test_structure_residual_preserves_post_normalization_split():
    model, x, signal, packed = fixture()
    d = lab.drawings(model, packed)
    torch.testing.assert_close(d.stem + d.residual + d.bias, d.latent)
    assert (d.latent - d.bypass).abs().max() > 0.001
    for layer in model.structure[2].parameters():
        layer.zero_()
    flat = lab.drawings(model, packed)
    torch.testing.assert_close(flat.latent, flat.bypass)
    assert (flat.residual == 0).all()


def test_pair_controls_and_unit_consistency():
    model, x, signal, packed = fixture()
    basis = lab.basis(model)
    d = lab.drawings(model, packed)
    a, b = np.triu_indices(8, 1)
    q = lab.query(model, signal, basis)
    z = lab.query(model, signal[:1] * 0, basis)
    fit = (q.dual[0].double().numpy(), q.latent[0].double().numpy())
    changes, parts, labels = lab.decomposition(q, d, a, b, q, q, z, fit)
    raw = changes["full"]
    np.testing.assert_allclose(parts["learned"] + parts["explicit"], raw, atol=1e-7)
    for key in ("fit_center", "protocol_center", "empty_center"):
        np.testing.assert_allclose(np.diff(raw, axis=1), np.diff(changes[key], axis=1), atol=1e-10)
    np.testing.assert_allclose(changes["fit_center"][a == 0, 0], 0, atol=3e-6)
    np.testing.assert_allclose(
        changes["equal_density"][labels["active_bits"] == 0], raw[labels["active_bits"] == 0], atol=5e-6
    )


def test_contribution_sign_and_shared_reference():
    score = np.array([[3.0, 2.0], [1.0, -3.0], [1.0, 2.0], [-2.0, 1.0]])
    centered = score - score.mean(axis=1, keepdims=True)
    result = lab.report(
        np.array([0, 1, 2, 3]),
        np.array([[0, 0], [1, 2], [2, 3], [3, 4]]),
        np.ones(4, bool),
        {"full": score, "fit_center": centered},
        {"same": score},
        {"count": np.ones(4)},
        {},
    )
    assert result["scores"]["full"]["assigned"] == 0.5 and result["scores"]["full"]["both"] == 0.25
    assert result["scores"]["fit_center"]["assigned"] == result["scores"]["fit_center"]["both"] == 0.5
    assert result["scores"]["full"]["same"] == 2 and result["scores"]["full"]["positive_same"] == 1
    assert result["contributions"]["same"]["intercept_projection"] == 1 and result["effective"] < 2


def test_energy_participation():
    assert lab.energy(torch.eye(8))["rank"] == 8
    assert lab.energy(torch.ones(5, 1))["rank"] == 1
