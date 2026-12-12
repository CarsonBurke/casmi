"""Integrated charge and analytic gradient on padded, repeated, cyclic graphs."""

import numpy as np
import pytest
import torch
import torch.utils._triton
from test_inverse_charge_tree import words

from casmi.inverse import charge_flux as flow
from casmi.inverse import charge_tree


def fixture():
    # Two non-bridge arcs appear as omitted extra bonds. The drawing recurs
    # after an empty slot, a depth-127 chain, and a single atom.
    a = np.array([[5, 3], [1, 0], [6, 4], [2, 1], [2, 3], [3, 4], [4, 1]])
    b = np.array([[i, i + 1] for i in range(127)])
    trees = [charge_tree.drawing(words(x))[0] for x in (a, b)]
    records = torch.from_numpy(np.concatenate(trees).view(np.int32))
    whole = torch.zeros((5, 24), dtype=torch.uint8)
    whole[:, 5] = torch.tensor([7, 0, 128, 1, 7])
    table = torch.tensor(
        [
            [0, 7, 0, 3, 2, 2],
            [0, 0, 0, 0, 0, 0],
            [7, 127, 0, 127, 0, 0],
            [7, 0, 0, 0, 0, 0],
            [0, 7, 0, 3, 2, 2],
        ],
        dtype=torch.int32,
    )
    cuts, rings = 137, 9
    counts = table[:, 3:].t()
    starts = (counts.cumsum(1, dtype=torch.int32) - counts).contiguous()
    incoming = torch.full((5, 2 * (cuts + rings + 6)), -1, dtype=torch.int32)
    for i, x in enumerate([a, None, b, None, a]):
        if x is None:
            continue
        first = starts[:, i].numpy() + np.array([0, cuts, cuts + rings])
        edge = np.concatenate([np.arange(int(counts[k, i])) + first[k] for k in range(3)])
        index = (edge[:, None] * 2 + np.arange(2)).ravel()
        src = x.ravel()
        for j, arm in enumerate(index):
            incident = index[(src == src[j]) & (index != arm)]
            incoming[: len(incident), arm] = torch.from_numpy(incident ^ 1).int()
    return flow.Tape(records, table, starts, whole, incoming, cuts, rings, torch.zeros((), dtype=torch.int32))


def test_uniform_occupation_is_exactly_neutral_at_all_edges():
    tree = fixture()
    y = flow.integrate(torch.ones(len(tree.incoming.T), flow.HEADS, dtype=torch.float64), tree)
    assert y.abs().max().item() < 1e-14
    with pytest.raises(ValueError):
        flow.integrate(y, tree)


def test_all_rotations_keep_site_mass_and_flux_changes_sign():
    tree = fixture()
    z = torch.randn(len(tree.incoming.T), flow.HEADS, dtype=torch.float64, requires_grad=True)
    out = flow.integrate(z, tree)
    rev = flow.integrate(z, tree, displaced=True)
    for result in (out, rev):
        assert torch.equal(result[::2, :4], -result[1::2, :4])
        # Representatives in the first drawing, one per vertex.
        location = [3, 2, tree.cuts * 2, 1, 5, 0, 4]
        p = (2 * result[location, 4:].exp() - 1) / 7
        torch.testing.assert_close(p.sum(0), torch.ones(4, dtype=p.dtype))
        # First bridge cuts the terminal vertex 5 alone.
        torch.testing.assert_close(result[0, :4] + 1 / 7, p[5])
    assert not torch.equal(out, rev)
    value = torch.randn_like(out)
    projected = torch.autograd.grad((value * out).sum(), z)[0]
    direction = torch.randn_like(z)
    step = 1e-5
    pos = flow.integrate(z + direction * step, tree)
    neg = flow.integrate(z - direction * step, tree)
    expected = ((pos - neg) * value).sum() / (2 * step)
    torch.testing.assert_close((projected * direction).sum(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.slow(reason="Cold Triton forward and backward for both assignment controls")
def test_all_rows_and_gradients_match_exact_integration():
    tree = fixture()
    dev = flow.Tape(*(x.cuda() if isinstance(x, torch.Tensor) else x for x in tree))
    z = torch.randn(len(tree.incoming.T), flow.HEADS, dtype=torch.float64, requires_grad=True)
    x = z.float().detach().cuda().requires_grad_()
    for displaced in (False, True):
        output = flow.integrate(z, tree, displaced=displaced)
        weight = torch.randn_like(output)
        grad = torch.autograd.grad(output, z, weight)[0]
        actual = flow.integrate(x, dev, displaced=displaced)
        deriv = torch.autograd.grad(actual, x, weight.float().cuda())[0]
        assert not dev.bad.item()
        torch.testing.assert_close(actual.cpu(), output.float(), rtol=1e-4, atol=4e-6)
        torch.testing.assert_close(deriv.cpu(), grad.float(), rtol=2e-4, atol=1e-5)
    dev.words[0] = -1
    flow.integrate(x, dev)
    assert dev.bad.item() == 1
