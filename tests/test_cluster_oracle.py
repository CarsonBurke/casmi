from itertools import product

import pytest
import torch

from casmi.inverse import poly_transfer_oracle
from casmi.inverse.cluster_oracle import polynomial


def example(n, edges):
    omega = torch.tensor([0, 0.49, -0.49, 2.0], dtype=torch.double)
    mass = torch.tensor([12, 14, 9, 31], dtype=torch.double)[:n]
    phase = torch.exp(-1j * mass[:, None] * omega)
    charge = torch.arange(1, n + 1, dtype=torch.double)
    keep = torch.tensor([0.61, 0.33, 0.85, 0.12], dtype=torch.double)[: len(edges)]
    src, dst = torch.tensor(edges, dtype=torch.int32).reshape(-1, 2).T
    exchange = torch.tensor([[0.4, 0.1], [0.05, 0.35], [0.2, 0.3], [0.7, 0.05]], dtype=torch.double)[
        : len(edges)
    ]
    return phase, charge / charge.sum(), keep, src, dst, exchange, torch.exp(-1j * 1.00782503 * omega)


def brute(z, c, p, src, dst, ab, h):
    """Four outcomes per bond. Compute reachability separately for each charge origin."""
    outcomes = list(product(range(4), repeat=len(p)))
    live = torch.tensor(outcomes) == 0
    reach = torch.eye(len(c), dtype=torch.bool).repeat(len(outcomes), 1, 1)
    for i, (u, v) in enumerate(zip(src, dst, strict=True)):
        reach[:, u, v] |= live[:, i]
        reach[:, v, u] |= live[:, i]
    for i in range(len(c)):
        reach = reach | (reach[:, :, i, None] & reach[:, None, i, :])
    mass = torch.where(reach[..., None], z, 1).prod(2)
    weight = torch.ones(len(outcomes), dtype=p.dtype)
    state = torch.tensor(outcomes)
    for i, (u, v) in enumerate(zip(src, dst, strict=True)):
        neutral = (1 - p[i]) * (1 - ab[i].sum())
        prob = torch.stack((p[i], neutral, (1 - p[i]) * ab[i, 0], (1 - p[i]) * ab[i, 1]))
        weight = weight * prob[state[:, i]]
        sign = reach[:, :, v].int() - reach[:, :, u].int()
        direction = (state[:, i] == 2).int() - (state[:, i] == 3).int()
        gain = (direction[:, None] * sign)[..., None]
        mass = mass * torch.where(gain == 1, h, torch.where(gain == -1, h.conj(), 1))
    return (weight[:, None, None] * c[:, None] * mass).sum((0, 1))


def with_adjoint(fn, args):
    z, c, p, _, _, ab, h = args
    variables = (z, c, p, ab, h)
    for x in variables:
        x.requires_grad_()
    y = fn(*args)
    dy = torch.tensor([1j, 0.1 - 0.9j, 2, -3j], dtype=z.dtype)
    return y, *torch.autograd.grad(y, variables, dy)


@pytest.mark.parametrize(
    "n,edges",
    [
        (3, [(0, 1), (2, 1), (0, 2)]),
        (3, [(0, 1), (1, 0), (2, 1)]),
        (4, [(0, 1), (1, 2), (2, 0), (2, 3)]),
        (4, [(0, 1), (2, 3)]),
    ],
)
def test_four_outcomes_and_gradients(n, edges):
    args = example(n, edges)
    actual = with_adjoint(polynomial, args)
    expected = with_adjoint(brute, args)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    y = actual[0]
    torch.testing.assert_close(y[0], torch.ones_like(y[0]))
    torch.testing.assert_close(y[1], y[2].conj())


def test_tree_reversal_preserves_directed_law_and_vjp():
    args = example(4, [(0, 2), (1, 2), (2, 3)])

    def tree(z, c, p, src, dst, ab, h):
        parent = torch.cat((dst, dst.new_tensor([-1])))
        k = torch.cat((p, p.new_zeros(1)))
        rates = torch.cat((ab, ab.new_zeros(1, 2)))
        return poly_transfer_oracle.polynomial(z[None], c[None], k[None], parent[None], rates[None], h)[0]

    def reroot(z, c, p, src, dst, ab, h):
        # Root moves from vertex 3 to vertex 0. Reverse 0-2 and 2-3, then reorder edges.
        reverse = torch.tensor([True, False, True])
        u = torch.where(reverse, dst, src)
        v = torch.where(reverse, src, dst)
        rates = torch.where(reverse[:, None], ab.flip(1), ab)
        ix = [2, 0, 1]
        return polynomial(z, c, p[ix], u[ix], v[ix], rates[ix], h)

    expected = with_adjoint(tree, args)
    for fn in (polynomial, reroot):
        for a, b in zip(with_adjoint(fn, args), expected, strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_broken_ring_with_alternate_path_has_no_transfer():
    args = example(3, [(0, 1), (1, 2), (2, 0)])
    z, _, p, _, _, ab, _ = args
    p[:] = torch.tensor([1, 1, 0])
    ab[2] = torch.tensor([1, 0])
    y, _, _, dk, dr, dh = with_adjoint(polynomial, args)
    torch.testing.assert_close(y, z.prod(0))
    assert not dr.any() and not dh.any()
    assert dk[2] == 0


def test_parallel_edges_must_both_break():
    z, c, p, src, dst, ab, h = example(2, [(0, 1), (0, 1)])
    ab[:, 0], ab[:, 1] = 1, 0
    cut = (1 - p).prod()
    separated = c[0] * z[0] * h.conj() ** 2 + c[1] * z[1] * h**2
    torch.testing.assert_close(polynomial(z, c, p, src, dst, ab, h), cut * separated + (1 - cut) * z.prod(0))


def test_isolated_atom_and_invalid_endpoint():
    args = example(1, [])
    y, _, _, dk, dr, dh = with_adjoint(polynomial, args)
    torch.testing.assert_close(y, args[0][0])
    assert dk.numel() == dr.numel() == 0 and not dh.any()
    with pytest.raises(ValueError, match="endpoint"):
        polynomial(*example(2, [(0, 2)]))
