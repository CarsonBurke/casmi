"""Adversarial tests for the ordering model, separate from the Triton parity fixtures."""

import pytest
import torch

from casmi.inverse import posterior_award
from casmi.inverse import relational as rel


def inputs():
    torch.manual_seed(334)
    mz = torch.tensor([218.987, 163.112, 114.124, 87.010, 74.234, 27.123, 0.0])
    ions = torch.zeros(2, 7, 16)
    ions[..., 0] = mz
    ions[..., 1] = 333.876 - mz
    ions[..., 2] = 333.876
    ions[..., 3] = torch.tensor([0.8, 0.25, 0.12, 0.25, 0.08, 0.50, 0.0])
    ions[..., 4] = 1000 * ions[..., 3]
    ions[..., 5] = torch.arange(7) % 2
    ions[..., 7:9] = 1
    ions[..., 9] = 2
    ions[..., 10] = 11 + 20 * ions[..., 5]
    valid = ions[..., 0] > 0
    ions[~valid] = 0
    sites = torch.zeros(2, 4, 6, 8, dtype=torch.uint8)
    sites[..., :4, 0] = torch.tensor([3, 1, 1, 4])
    sites[..., :4, 1] = 65
    sites[..., :4, 2] = torch.tensor([1, 2, 2, 1])
    sites[..., :4, 4:6] = torch.tensor([[2, 0], [1, 3], [2, 4], [3, 0]])
    sites[:, 1, :4, 0] = torch.tensor([1, 3, 1, 4])
    sites[:, 2, :4, 0] = torch.tensor([3, 1, 4, 1])
    available = torch.tensor([[True, True, True, False], [True, False, True, True]])
    sites[~available] = 0
    return ions, valid, sites, torch.randn(2, 4), available


def test_rooted_identity_topology_and_bonds():
    sites = inputs()[2][0, 0]
    first = rel.rooted(sites)
    assert first.min() == 0 and first.max() < rel.VOCAB
    assert first.dtype == torch.int16 and (first[:4] > 0).all()
    reorder = sites.clone()
    reorder[..., 4:] = reorder[..., 4:].flip(-1)
    assert torch.equal(first, rel.rooted(reorder))
    reverse = sites.clone()
    reverse[:4] = sites[:4].flip(0)
    edges = reverse[:, 4:]
    reverse[:, 4:] = torch.where(edges > 0, 5 - edges, 0)
    assert torch.equal(first[:4].flip(0), rel.rooted(reverse)[:4])
    changed = sites.clone()
    changed[1, 5] += 64
    changed[2, 4] += 64
    second = rel.rooted(changed)
    assert torch.equal(first[:, 0], second[:, 0])
    assert first[1, 1] != second[1, 1] and first[0, 2] != second[0, 2]


def test_scrambles_conserve_marginals():
    ions, valid, sites, *_ = inputs()
    codes = rel.rooted(sites)
    shuffled = rel.misalign_sites(codes)
    assert not torch.equal(shuffled, codes)
    assert torch.equal(shuffled.sort(-2).values, codes.sort(-2).values)
    assert torch.equal(shuffled == 0, codes == 0)
    moved = rel.misalign_scans(ions, valid)
    assert not torch.equal(moved, ions)
    assert torch.equal(moved[..., :5], ions[..., :5])
    assert torch.equal(moved.sort(1).values, ions.sort(1).values)
    assert torch.equal(moved[..., 10][valid], (11 + 20 * moved[..., 5])[valid])


@pytest.mark.parametrize("prior", [False, True])
def test_menu_equivariance_padding_and_ion_order(prior):
    x, v, g, p, a = inputs()
    reader = rel.Reader(prior=prior)
    with torch.no_grad():
        y, m = reader(x, v, g, p, a)
        z, t = reader(x.flip(1), v.flip(1), g.flip(1), p.flip(1), a.flip(1))
        torch.testing.assert_close(y, z.flip(1))
        torch.testing.assert_close(m, t)
        x[..., 5][v] += 500
        x[~v] = 2
        g[~a] = g[0, 0].clone()
        p[~a] = 1e6
        z, t = reader(x, v, g, p, a)
        torch.testing.assert_close(y, z)
        torch.testing.assert_close(m, t)
        assert torch.isneginf(y[~a]).all() and torch.isfinite(y[a]).all()
        y2, m2 = reader(x, v, g, p, a, intervention="scans")
        assert torch.equal(y, y2) is prior
        assert torch.equal(m, m2) is prior


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_complete_menu_null_and_gradients(dtype):
    x, v, g, p, a = inputs()
    a[1] = False
    reader = rel.Reader()
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        y, miss = reader(x, v, g, p, a)
    target = torch.tensor([1, 4])
    loss = posterior_award.posterior_loss(y, target, available=a, miss_logit=miss)
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    for name, param in reader.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert reader.ions.input[0].weight.grad.norm() > 0
    assert reader.word.grad.norm() > 0
    assert reader.null[-1].weight.grad.norm() > 0


def test_ion_precision_and_ce_survive_to_slots():
    x, v, *_ = inputs()
    encoder = rel.IonEncoder()
    modified = x.clone()
    modified[:, 1, 0] += 0.01123
    modified[:, 1, 1] -= 0.01123
    original = encoder(x, v)
    assert not torch.allclose(original, encoder(modified, v))
    modified = x.clone()
    modified[..., 10] = 42 - x[..., 10]
    assert not torch.allclose(original, encoder(modified, v))
