import math

import torch
from torch.nn.functional import cross_entropy

from casmi.omni.contracts import Scores, Units
from casmi.omni.objective import challenger_readout


def grid(width: int, counts: list[tuple[int, int]], truths: list[list[int]]) -> Units:
    k, n = torch.tensor(counts).T
    truth = torch.tensor(truths)
    col = torch.arange(width)
    member = torch.arange(truth.shape[1]) < k[:, None]
    live = member[:, :, None] & (col < n[:, None, None])
    columns = col.expand(len(k), -1)
    return Units(k, n, truth, columns, member, live, live, columns.float(), None)


def test_challengers_union_four_per_member_and_selector_and_keep_all_truths():
    u = grid(16, [(2, 15)], [[12, 13]])
    ll = torch.tensor([[
        [90, 80, 70, 60, 5, 4, 3, 2, 1, 0, -10, -20, 1000, -30, -40, 10000],
        [5, 4, 3, 2, 90, 80, 70, 60, 1, 0, -10, -20, -30, 1000, -40, 10000],
    ]], dtype=torch.float64, requires_grad=True)
    col = torch.arange(16, dtype=ll.dtype)
    offset = ((col >= 8) & (col < 12)) * 200
    r = torch.stack((offset + col / 2, offset - col / 2)).unsqueeze(0).requires_grad_()
    w = torch.ones_like(ll, requires_grad=True)
    ordinary = torch.tensor([True])

    loss = challenger_readout(Scores(ll, w, r), u, ordinary)
    # LL supplies 0–3 for member 0 and 4–7 for member 1. LL + R supplies 8–11.
    # Both members get columns 0–13, including the two truths and no padding.
    centred = r[0] - r[0].flip(0)
    expected = cross_entropy(centred[:, :14], u.truth[0], reduction="sum")
    torch.testing.assert_close(loss, expected)

    row_shift = torch.tensor([[[25.0], [-50.0]]], dtype=r.dtype)
    col_shift = col / 20
    shifted = Scores(ll + row_shift + col_shift, w, r + row_shift - col_shift / 2)
    torch.testing.assert_close(challenger_readout(shifted, u, ordinary), loss)

    loss.backward()
    assert ll.grad is None and w.grad is None
    assert torch.count_nonzero(r.grad[..., :14]) == 28
    assert torch.count_nonzero(r.grad[..., 14:]) == 0


def test_challengers_short_slates_skip_padding_matched_and_singletons():
    u = grid(3, [(2, 2), (2, 2), (1, 1), (0, 0)], [[0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]])
    active = u.live & (torch.arange(4) == 0)[:, None, None]
    ll = torch.zeros_like(u.live, dtype=torch.float64).masked_fill(~active, torch.nan).requires_grad_()
    r = ll.detach().clone().requires_grad_()
    ordinary = torch.tensor([True, False, True, True])
    w = torch.ones_like(ll)

    loss = challenger_readout(Scores(ll, w, r), u, ordinary)
    torch.testing.assert_close(loss, loss.new_tensor(2 * math.log(2)))
    loss.backward()
    assert ll.grad is None
    assert torch.all(torch.isfinite(r.grad))
    assert torch.count_nonzero(r.grad[active]) == 4
    assert torch.count_nonzero(r.grad[~active]) == 0

    improved = r.detach().clone()
    improved[0, 0, 0] = improved[0, 1, 1] = 1000
    improved_loss = challenger_readout(Scores(ll, w, improved), u, ordinary)
    assert torch.isfinite(improved_loss) and 0 <= improved_loss < loss
