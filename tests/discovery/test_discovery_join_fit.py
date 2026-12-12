from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from casmi.inverse import isomer, pair_objective
from casmi.inverse import join_objective as loss
from scripts.discovery import join_fit


def test_compact_and_cycle_at_exact_owner_offsets():
    links = SimpleNamespace(
        index=np.array([[3, 4], [7, -1], [-1, -1], [8, -1]]),
        partner=np.array([[1, 3], [0, -1], [-1, -1], [0, -1]]),
        counter=np.array([[7, 8], [3, -1], [-1, -1], [4, -1]]),
    )
    rows = np.array([[[0, 2, 1], [3, 3, 3]], [[1, 3, 2], [0, 0, 0]]])
    live = np.array([[True, True, True], [True, False, False]])
    picked = join_fit.schedule(rows, live, links)
    assert picked.shape == (2, 2, 5, 2)
    assert picked[0, 0].T.tolist() == [[0, 1, 3, 7, 1], [2, 0, 7, 3, 1]]
    assert picked[1, 1].T.tolist() == [[0, 3, 4, 8, 1], [0, 0, 0, 0, 0]]
    links.index[1] = [-1, 7]
    with pytest.raises(ValueError, match="noncompact"):
        join_fit.schedule(rows, live, links)


def test_transfer_removes_molecule_bias_and_constant_observations():
    m = torch.tensor([[[2.0, -1.0], [-1.0, 1.0]], [[-5.0, 4.0], [-3.0, 4.0]]])
    mask = torch.tensor([True, False])
    direct, transfer = loss.penalties(m, mask)
    other, ident = loss.penalties(m + torch.tensor([10.0, 6.0]), mask)
    assert direct > other
    torch.testing.assert_close(transfer, ident, atol=0, rtol=0)
    torch.testing.assert_close(transfer, loss.penalties(m.flip((1, 2)), mask)[1])
    torch.testing.assert_close(loss.penalties(m[:, :1].expand_as(m), mask)[1], torch.tensor(2.0).log())


def test_gradients_equal_explicit_exchange_with_inactive_rows():
    xs = [torch.randn(3, 5, requires_grad=True) for _ in range(6)]
    query, partner, first, second, swap_first, swap_second = xs
    live = torch.tensor([True, True, False])
    actual = loss.exchange(*xs, live)
    direct, transfer = 0, 0
    for i in range(2):
        for q, p, a, b in [(query, partner, first, swap_first), (partner, query, second, swap_second)]:
            pos = q[i] @ a[i] - q[i] @ b[i]
            neg = p[i] @ a[i] - p[i] @ b[i]
            direct += F.softplus(-pos) / 2
            transfer += F.softplus((neg - pos) / 2) / 2
    torch.testing.assert_close(actual, (direct, transfer))
    for target, got in zip((direct, transfer), actual, strict=True):
        g = torch.autograd.grad(got, xs, retain_graph=True)
        torch.testing.assert_close(g, torch.autograd.grad(target, xs, retain_graph=True))
        assert all(x[-1].count_nonzero() == 0 for x in g)


@pytest.mark.parametrize("arm", loss.ARMS)
def test_retains_control_objective_and_updates_both_towers(arm):
    model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(16,)).eval()
    ids = torch.tensor([[2, 5], [1, 3], [4, 0]])
    live = torch.tensor([True, True, False])
    observed = (ids, torch.ones_like(ids).float())
    bits = torch.eye(16)
    args = (
        model,
        *observed,
        bits[:3],
        torch.tensor([0, 0, 0]),
        live,
        bits[3:6],
        torch.tensor([0, 0, 0]),
        torch.zeros(3),
    )
    expected = pair_objective.objective(*args)
    out = loss.objective(
        *args,
        anchor=torch.arange(3),
        partner=(ids.flip(0), observed[1]),
        partner_bits=bits[6:9],
        swapped=bits[9:15],
        active=live,
        arm=arm,
    )
    torch.testing.assert_close(out[1:5], expected[1:])
    extra = {"decoy": out[5], "transfer": out[6], "both": out[5] + out[6]}[arm]
    torch.testing.assert_close(out[0], expected[0] + extra)
    extra.backward()
    for weight in (model.mass, model.structure[0].weight):
        assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
