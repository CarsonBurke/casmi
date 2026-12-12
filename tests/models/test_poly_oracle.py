import pytest
import torch

from casmi.inverse.poly_oracle import enumerate_components, polynomial

ORACLES = [enumerate_components, polynomial]


def forest():
    # A fork with a chain, and a disconnected edge plus an isolated vertex.
    parent = torch.tensor([[2, 2, 4, 4, -1], [1, -1, -1, -1, -1]], dtype=torch.int32)
    masses = torch.tensor([[1, 7, 3, 8, 2], [9, 6, 2, 0, 0]], dtype=torch.double)
    omega = torch.tensor([0, 0.21, -0.21, 2.3], dtype=torch.double)
    phase = torch.exp(1j * masses[..., None] * omega)
    phase[1, 3:] = 0
    charge = torch.tensor([[0.2, 0, 0.3, 0.1, 0.4], [0.25, 0.3, 0.45, 0, 0]], dtype=torch.double)
    keep = torch.tensor([[0.2, 0.8, 0.65, 0.5, 0], [0.35, 0, 0, 0, 0]], dtype=torch.double)
    return phase, charge, keep, parent


@pytest.mark.parametrize("solve", ORACLES)
def test_normalization_forest_and_extremes(solve):
    z, c, p, parent = forest()
    y = solve(z, c, p, parent)
    torch.testing.assert_close(y[:, 0], torch.ones_like(y[:, 0]))
    torch.testing.assert_close(y[:, 1], y[:, 2].conj())
    assert (y.abs() <= 1 + 1e-14).all()
    isolated = (z * c[..., None]).sum(1)
    torch.testing.assert_close(solve(z, c, torch.zeros_like(p), parent), isolated)
    intact = torch.stack((z[0].prod(0), 0.55 * z[1, :2].prod(0) + 0.45 * z[1, 2]))
    torch.testing.assert_close(solve(z, c, (parent >= 0).double(), parent), intact)
    torch.testing.assert_close(y[1], 0.35 * intact[1] + 0.65 * isolated[1])


@pytest.mark.parametrize("solve", ORACLES)
def test_translation_of_charged_atom(solve):
    z, c, p, parent = forest()
    c.zero_()
    c[:, 0] = 1
    shift = torch.exp(1j * torch.tensor([0, 0.63, -0.63, 6.9], dtype=torch.double))
    translated = z.clone()
    translated[:, 0] *= shift
    torch.testing.assert_close(solve(translated, c, p, parent), solve(z, c, p, parent) * shift)


@pytest.mark.parametrize("solve", ORACLES)
def test_new_root_preserves_undirected_edges(solve):
    z, c, p, parent = (x[:1] for x in forest())
    # Root at old vertex 0. New edges are 1->2, 3->4, 4->2, 2->0 in old labels.
    order = [1, 3, 4, 2, 0]
    reroot = torch.tensor([[3, 2, 3, 4, -1]])
    result = solve(z[:, order], c[:, order], p[:, [1, 3, 2, 0, 4]], reroot)
    torch.testing.assert_close(result, solve(z, c, p, parent))


@pytest.mark.parametrize("singular", [False, True])
def test_complex_gradients_and_directional_derivative(singular):
    z, c, p, parent = forest()
    if singular:
        # Exact zero of 1-p+p*z on a leaf. A backwards pass dividing by it fails.
        z[0, 3, 3] = -1
        p[0, :2] = torch.tensor([0.0, 1.0])
    inputs = tuple(x.requires_grad_() for x in (z, c, p))
    cotangent = torch.tensor([[1j, 1, -0.5j, 2 + 3j], [2, 1j, -0.3, 1 - 1j]], dtype=z.dtype)
    values = [solve(*inputs, parent) for solve in ORACLES]
    torch.testing.assert_close(*values)
    gradients = [torch.autograd.grad(y, inputs, cotangent) for y in values]
    for a, b in zip(*gradients, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    dz, dc, dp = gradients[1]
    assert not dp[parent < 0].any()
    assert not dz[1, 3:].any() and not dc[1, 3:].any()
    # Exercise the real adjoint of a complex objective, including phase angles.
    direction = torch.arange(c.numel(), dtype=c.dtype).view_as(c) * 0.03
    direction[1, 3:] = 0
    dc_step = torch.zeros_like(c)
    dc_step[:, 0], dc_step[:, 2] = 1, -1
    dp_step = torch.where((p > 0) & (p < 1), direction, 0)
    tangent = (1j * z * direction[..., None], dc_step, dp_step)
    analytic = sum((g.conj() * d).real.sum() for g, d in zip(gradients[1], tangent, strict=True))

    def evaluate(t):
        y = enumerate_components(
            z * torch.exp(1j * t * direction[..., None]), c + t * dc_step, p + t * dp_step, parent
        )
        return (cotangent.conj() * y).real.sum()

    eps = 1e-5
    with torch.no_grad():
        finite = (evaluate(eps) - evaluate(-eps)) / (2 * eps)
    torch.testing.assert_close(analytic, finite, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("solve", ORACLES)
def test_empty_axes(solve):
    for n, length in [(0, 5), (2, 0)]:
        args = [x[:n, :length] for x in forest()]
        y = solve(*args)
        assert y.shape == (n, 4) and not y.any()


@pytest.mark.parametrize("solve", ORACLES)
def test_root_only_has_zero_keep_gradient(solve):
    z, c, p, parent = forest()
    p.requires_grad_()
    y = solve(z, c, p, torch.full_like(parent, -1))
    assert not torch.autograd.grad(y.real.sum(), p)[0].any()


@pytest.mark.parametrize("solve", ORACLES)
def test_reject_back_edge(solve):
    z, c, p, parent = forest()
    parent[0, 4] = 2
    with pytest.raises(ValueError, match="parent"):
        solve(z, c, p, parent)
