"""Synthetic fixtures for the score and intervention accounting."""

import numpy as np
import torch

from casmi.inverse import cleavage
from casmi.inverse.cleavage_pack import Batch
from scripts.discovery import cleavage_audit as audit


def fixture():
    torch.manual_seed(924)
    cut = torch.zeros(4, 24, dtype=torch.uint8)
    hit = torch.zeros(6, 8, dtype=torch.uint8)
    hit[:, :4] = torch.tensor(
        [[0, 0, 0, 4], [0, 1, 0, 4], [1, 1, 1, 5], [0, 0, 0, 4], [2, 0, 0, 4], [0, 0, 0, 0]]
    )
    batch = Batch(
        cut,
        cut,
        cut.new_zeros(4, 2, 4),
        torch.tensor([0, 0, 1, 0], dtype=torch.int32),
        torch.arange(4) < 3,
        hit,
        torch.tensor([0, 1, 1, 2, 2, 0], dtype=torch.int32),
        torch.arange(6) < 5,
        torch.tensor(False),
    )
    s, m = torch.randn(4, 2, 32), torch.randn(6, 32)
    x = torch.zeros((1, 3, 16))
    x[0, :, 0] = torch.tensor([50.0, 51.0, 50.001])
    x[0, :, 3] = torch.tensor([0.6, 0.4, 1])
    x[0, :, 4] = torch.tensor([20.0, 10.0, 30.0])
    x[0, :, 5] = torch.tensor([0.0, 0.0, 1.0])
    return (batch, s, m, torch.tensor([2.0]), 3, 3), x


def test_observation_means_and_repetition():
    _, x = fixture()
    typical, weight, scale = audit.scan_context(x)
    torch.testing.assert_close(typical[0, :2, 0], x[0, :2, 3].sqrt().mean().expand(2))
    torch.testing.assert_close(typical[0, 2, 0], torch.tensor(1.0))
    assert weight.tolist() == [[0.5, 1.0, 0.5]]
    assert np.isclose(scale.item(), 2 / 3)
    x[0, 2, 6] = 1
    assert audit.scan_context(x)[1].tolist() == [[1.0, 1.0, 1.0]]


def test_counterfactual_reader_reproduces_signed_formula():
    inputs, x = fixture()
    b, s, m, exposure, w, d = inputs
    net = cleavage.Reader(True).requires_grad_(False)
    with torch.no_grad():
        trial, g = audit.interventions(net, inputs, x)
        torch.testing.assert_close(trial[0], net(*inputs))
        reverse = b.hit.clone()
        reverse[:, 2] = 1 - reverse[:, 2]
        torch.testing.assert_close(
            trial[audit.ARMS.index("reverse")], net(b._replace(hit=reverse), s, m, exposure, w, d)
        )
        torch.testing.assert_close(
            trial[0], trial[audit.ARMS.index("absence_only")] + trial[audit.ARMS.index("no_absence")]
        )
        assert trial.shape == (len(audit.ARMS) + len(audit.COUNTS) + len(audit.PROJECTIONS), 1, 3)
        assert trial[:, :, 2].count_nonzero() == 0
        assert torch.isfinite(g).all() and g.shape == (1, 64)
        assert np.allclose(
            trial[audit.ARMS.index("binary")].numpy(), np.log(2) / np.sqrt(2) * np.array([[2, 2, 0]])
        )
        single = net.paired
        net.paired = False
        torch.testing.assert_close(trial[audit.ARMS.index("no_feedback")], net(*inputs))
        net.paired = single


def test_projection_matches_directional_gradient():
    inputs, x = fixture()
    b, s, m, exposure, w, d = inputs
    net = cleavage.Reader(True).requires_grad_(False)
    with torch.no_grad():
        trial, _ = audit.interventions(net, inputs, x)
        # Entire derivative from a small perturbation of only the first
        # candidate's signed root coordinates in the exchange direction.
        direction = torch.zeros_like(s)
        direction[:2, :, :15] = s[:2, :, :15].flip(1) - s[:2, :, :15]
        eps = 1e-3
        a = net(b, s + eps * direction, m, exposure, w, d)
        c = net(b, s - eps * direction, m, exposure, w, d)
        g = trial[len(audit.ARMS) + len(audit.COUNTS)][0, 0]
        torch.testing.assert_close(g, ((a - c) / (2 * eps))[0, 0], atol=4e-4, rtol=0.01)


def test_historical_ties_are_lexical_and_missing_stays_unpaid():
    from scripts.discovery import cleavage_audit_grade as grade

    z = np.array([[2, 2, -np.inf], [3, 3, -np.inf], [3, 2, 1]], np.float32)
    keys = np.array([["B", "A", ""], ["B", "A", ""], ["A", "B", "C"]])
    target = np.array([0, 1, 3])
    paid, leader = grade.ordered(z, target, keys)
    assert leader.tolist() == [1, 1, 0]
    np.testing.assert_equal(paid[:, 0], [0.5, 1.0, 0.0])
    expected, _ = grade.ordered(z, target, None)
    np.testing.assert_equal(expected[:, 0], [0.75, 0.75, 0.0])
    same = np.zeros_like(z, bool)
    same[0, 1] = True
    result = grade.rivals(z, target, np.isfinite(z), same)
    assert result[0, 0] == 0.5 and result[1, 1] == 0.5
    assert np.isnan(result[2]).all()


def test_alias_pool_neutralization_and_dropout():
    inputs, x = fixture()
    net = cleavage.Reader(True).requires_grad_(False)
    for p in net.parameters():
        p.zero_()
    with torch.no_grad():
        trial, g = audit.interventions(net, inputs, x)
    assert not g.any()
    pooled = trial[audit.ARMS.index("uniform_alias")]
    assert torch.isclose(
        pooled[0, 0], torch.tensor((2 * np.log1p(0.28) - 0.28) / np.sqrt(2), dtype=torch.float32)
    )
    assert not torch.isclose(trial[0, 0, 0], pooled[0, 0])
    torch.testing.assert_close(trial[0], trial[audit.ARMS.index("no_feedback")])
    assert trial[audit.ARMS.index("h_zero_only"), 0, 0] < trial[0, 0, 0]
