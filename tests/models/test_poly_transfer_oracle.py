import pytest
import torch

from casmi.inverse import poly_oracle
from casmi.inverse.poly_transfer_oracle import enumerate_components, polynomial

ORACLES = (enumerate_components, polynomial)


def example():
    parent = torch.tensor([[3, 3, 3, -1], [1, -1, -1, -1]], dtype=torch.int32)
    masses = torch.tensor([[10, 12, 15, 6], [1, 17, 8, 0]], dtype=torch.double)
    frequency = torch.tensor([0, 0.41, -0.41, 2.17], dtype=torch.double)
    phase = torch.exp(-1j * masses[..., None] * frequency)
    phase[1, -1] = 0
    charge = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.0, 0.75, 0.25, 0.0]], dtype=torch.double)
    keep = torch.tensor([[0.12, 0.67, 0.44, 0], [0.6, 0, 0, 0]], dtype=torch.double)
    exchange = torch.tensor(
        [
            [[0.3, 0.6], [0.2, 0.1], [0.1, 0.45], [0, 0]],
            [[0.2, 0.25], [0, 0], [0, 0], [0, 0]],
        ],
        dtype=torch.double,
    )
    return phase, charge, keep, parent, exchange, torch.exp(-1j * frequency * 1.00782503)


@pytest.mark.parametrize("solve", ORACLES)
def test_directed_cut_and_opposite_products(solve):
    z, c, p, parent, ab, h = example()
    p.zero_()
    ab[0, :3] = torch.tensor([1, 0])
    ab[1, 0] = torch.tensor([0, 1])
    y = solve(z, c, p, parent, ab, h)
    # All three leaves donate to the center. The other row has the reverse cut.
    leaves = (z[0, :3] * c[0, :3, None]).sum(0)
    torch.testing.assert_close(y[0], leaves * h.conj() + c[0, 3] * z[0, 3] * h**3)
    torch.testing.assert_close(y[1], 0.75 * z[1, 1] * h.conj() + 0.25 * z[1, 2])


@pytest.mark.parametrize("solve", ORACLES)
def test_normalization_and_no_exchange(solve):
    z, c, p, parent, ab, h = example()
    y = solve(z, c, p, parent, ab, h)
    torch.testing.assert_close(y[:, 0], torch.ones_like(y[:, 0]))
    torch.testing.assert_close(y[:, 1], y[:, 2].conj())
    baseline = poly_oracle.polynomial(z, c, p, parent)
    torch.testing.assert_close(solve(z, c, p, parent, ab * 0, h), baseline)
    torch.testing.assert_close(solve(z, c, p, parent, ab, torch.ones_like(h)), baseline)
    p = (parent >= 0).double()
    torch.testing.assert_close(solve(z, c, p, parent, ab, h), poly_oracle.polynomial(z, c, p, parent))


def test_reroot_swaps_only_the_reversed_transfer_and_its_gradient():
    z, c, p, parent, ab, h = example()
    z, c, p, ab = (x[:1].requires_grad_() for x in (z, c, p, ab))
    h.requires_grad_()
    y = polynomial(z, c, p, parent[:1], ab, h)
    # Leaves 1,2 still point to 3, but 3 now points to 0.
    nodes = [1, 2, 3, 0]
    edges = [1, 2, 0, 3]
    rates = torch.cat((ab[:, 1:3], ab[:, :1].flip(-1), ab[:, 3:]), 1)
    reroot = torch.tensor([[2, 2, 3, -1]])
    alt = polynomial(z[:, nodes], c[:, nodes], p[:, edges], reroot, rates, h)
    torch.testing.assert_close(alt, y)
    grads = [torch.autograd.grad(out, (z, c, p, ab, h), h[None]) for out in (y, alt)]
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("singular", [False, True])
def test_directed_complex_adjoint(singular):
    z, c, p, parent, ab, h = example()
    if singular:
        # M and branch both vanish at this cut. Other branches include deterministic retention.
        p[0, :2] = torch.tensor([0, 1])
        ab[0, 0] = torch.tensor([0.5, 0])
        h[-1] = -1
    variables = tuple(x.requires_grad_() for x in (z, c, p, ab, h))
    dy = torch.tensor([[1j, 3, 1 - 1j, 2j], [1, 0.5j, -2, -3j]], dtype=z.dtype)
    outputs = [solve(z, c, p, parent, ab, h) for solve in ORACLES]
    torch.testing.assert_close(*outputs)
    grads = [torch.autograd.grad(y, variables, dy) for y in outputs]
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    _, _, dk, dr, _ = grads[1]
    assert not dk[parent < 0].any() and not dr[(parent < 0) | (p == 1)].any()
    # Independent finite difference in a non-symmetric transfer direction.
    step = torch.zeros_like(ab)
    step[:, 0, 0] = 0.6
    step[:, 2, 1] = -0.25
    step[parent < 0] = 0

    def loss(t):
        value = enumerate_components(z, c, p, parent, ab + t * step, h)
        return (dy.conj() * value).real.sum()

    with torch.no_grad():
        eps = 1e-5
        fd = (loss(eps) - loss(-eps)) / (2 * eps)
    torch.testing.assert_close((dr * step).sum(), fd, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("solve", ORACLES)
def test_isolated_charge_has_no_transfer_gradient(solve):
    z, c, p, parent, ab, h = example()
    ab.requires_grad_()
    h.requires_grad_()
    y = solve(z, c, p * 0, torch.full_like(parent, -1), ab, h)
    torch.testing.assert_close(y, (c[..., None] * z).sum(1))
    for g in torch.autograd.grad(y.imag.sum(), (ab, h)):
        assert not g.any()
