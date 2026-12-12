"""Paired algebra checks independent of any trained weights."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.discovery import isomer_grade_probe as probe


def test_same_bits_cancel_only_in_unnormalized_coordinates():
    q = torch.tensor([[3.0, 1.0, 6.0, 4.0]])
    bits = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]])
    hidden = torch.tensor([[[0.0], [2.0]]])
    for x in (bits, torch.nn.functional.normalize(bits, dim=2)):
        a = torch.cat((x, hidden), dim=2)
        out = probe.components(q, a, 3)
        expected = torch.einsum("id,ikd->ik", q, a)
        torch.testing.assert_close(out["replay"], expected)
        torch.testing.assert_close(out["bits"] + out["latent"], -expected)
        change = out["without_shared"].diff(dim=1).abs()
        if x is bits:
            assert change.item() == 0.0
        else:
            assert change.item() > 0.0


def test_uniform_intervention_holds_direction_fixed():
    # Two 1-bit channels and two scalar residual heads.
    y = torch.tensor([[[1.0, 6.0, 8.0, 4.0], [0.0, 9.0, 4.0, 1.0]]])
    w = torch.tensor([[0.25, 0.75]])
    h = torch.tensor([[0.8, 0.2]])
    shift = probe.reweight(y, w, h, widths=(1, 1))
    uniform = y / torch.cat((w, h), dim=1)[:, None, :] * 0.5
    torch.testing.assert_close((uniform - y).sum(2), shift["uniform_both"])
    torch.testing.assert_close((uniform - y)[:, :, :2].sum(2), shift["uniform_bits"])


def test_average_tied_closest_rivals_before_averaging_answers():
    c = SimpleNamespace(
        edges=SimpleNamespace(
            owner=np.array([0, 0, 1, 1]),
            best=np.array([1.0, 0.9]),
            value=np.array([1.0, 1.0, 0.8, 0.9]),
            slot=np.array([0, 2, 3, 4]),
        ),
        answers=np.array([8, 11]),
        layout=SimpleNamespace(starts=np.array([7, 9]), scores=np.array([0, 3, 6])),
    )
    owners, query, axis, physical, slots = probe.selection(c)
    np.testing.assert_array_equal(owners, [0, 1])
    np.testing.assert_array_equal(physical[slots], [[8, 7], [8, 9], [11, 10]])
    np.testing.assert_array_equal(axis, [[1, 0], [1, 2], [5, 4]])
    result = probe.average(probe.win(np.array([[2, 1], [2, 2], [1, 2]])), query)
    np.testing.assert_allclose(result, [0.75, 0])
