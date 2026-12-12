"""Numerical and symmetry contracts for pooling four rooted site IDs."""

import pytest
import torch
import torch.utils._triton  # Register the cache cleared by the shared GPU fixture.

from casmi.inverse.rel_pool import pool, reference


def _tiny(dtype=torch.float32):
    codes = torch.tensor(
        [
            [
                [[3, 3, 3, 2], [0, 0, 0, 0], [6, 5, 4, 3]],
                [[0, 0, 0, 0]] * 3,
                [[2, 3, 4, 5], [1, 2, 3, 4], [2, 3, 4, 5]],
            ],
            [
                [[6, 6, 6, 6], [3, 6, 4, 2], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [7, 7, 7, 7], [0, 0, 0, 0]],
                [[5, 1, 3, 7]] * 3,
            ],
        ],
        dtype=torch.int16,
    )
    weights = torch.arange(2 * 8 * 16, dtype=torch.float32).sin().reshape(2, 8, 16)
    weights[:, 0] = 1000.0
    return weights.to(dtype).requires_grad_(), codes


def _independent(table, codes):
    rows = []
    for weights, menu in zip(table.double(), codes, strict=True):
        results = []
        for sites in menu:
            values = [sum(weights[q] for q in site) / 2 for site in sites.tolist() if any(site)]
            if not values:
                results.append(weights[0] * 0.0)
                results[-1] = results[-1].repeat(3)
                continue
            x = torch.stack(values)
            factor = torch.cat((torch.ones_like(x[:1]), x.exp()))
            marginal = factor.mean(0)
            paired = (factor * factor.roll(-1, -1)).mean(0)
            results.append(
                torch.cat((x.mean(0), marginal.log(), (paired / marginal / marginal.roll(-1)).log()))
            )
        rows.append(torch.stack(results))
    return torch.stack(rows)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_independent_site_likelihood_and_gradient(dtype):
    table, codes = _tiny(dtype)
    actual = pool(table, codes)
    oracle = _independent(table, codes)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, oracle.float(), rtol=2e-6, atol=6e-7)
    assert not actual[0, 1].any()
    upstream = torch.arange(actual.numel(), dtype=torch.float32).cos().reshape_as(actual)
    grad = torch.autograd.grad(actual, table, upstream)[0]
    expected = torch.autograd.grad(oracle, table, upstream.double())[0]
    torch.testing.assert_close(grad, expected, rtol=4e-6, atol=6e-7)
    assert not grad[:, 0].any()


def test_permuting_sites_preserves_even_share_of_correlated_channels():
    table, codes = _tiny()
    native = pool(table, codes)
    reordered = pool(table, codes.flip(-2).flip(-1))
    torch.testing.assert_close(native, reordered)
    torch.testing.assert_close(pool(table, codes.flip(1)), native.flip(1))
    rotated = pool(table.roll(1, -1), codes)
    torch.testing.assert_close(rotated, torch.cat([x.roll(1, -1) for x in native.chunk(3, -1)], -1))


def test_large_logit_and_empty_offer_are_finite():
    table, codes = _tiny()
    x = pool(table * 500, codes)
    assert torch.isfinite(x).all()
    assert torch.isfinite(torch.autograd.grad(x.sum(), table)[0]).all()
    assert pool(table, codes[:, :0].contiguous()).shape == (2, 0, 48)


def test_shared_site_changes_pair_credit_with_fixed_marginals():
    table = torch.zeros(1, 3, 16)
    table[0, 1, :2] = 2
    codes = torch.tensor([[[[1] * 4, [2] * 4]]], dtype=torch.int16)
    linked = pool(table, codes)
    table[0, 1, 1] = 0
    table[0, 2, 1] = 2
    separated = pool(table, codes)
    torch.testing.assert_close(linked[..., :32], separated[..., :32])
    assert linked[0, 0, 32] > 0 > separated[0, 0, 32]


@pytest.mark.parametrize("invalid", [-1, 0, 8])
def test_reject_bad_code(invalid):
    table, codes = _tiny()
    codes[0, 0, 0, 0] = invalid
    with pytest.raises(ValueError, match="positive IDs"):
        pool(table, codes)


def test_reject_wrong_shape_and_storage():
    table, codes = _tiny()
    for bad_table, bad_codes in (
        (table.double(), codes),
        (table[..., :8], codes),
        (table, codes.long()),
        (table, codes.transpose(1, 2)),
        (table, codes[:1]),
        (table, codes[..., :0, :]),
    ):
        with pytest.raises(ValueError):
            pool(bad_table, bad_codes)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gpu_both_directions_and_guard(dtype):
    table, codes = (x.cuda() for x in _tiny(dtype))
    actual = pool(table, codes)
    expected = reference(table, codes)
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=1e-6)
    grad = torch.arange(2 * 3 * 96, device="cuda").float().sin().view(2, 3, 96)[..., ::2]
    torch.testing.assert_close(
        torch.autograd.grad(actual, table, grad)[0],
        torch.autograd.grad(expected, table, grad)[0],
        rtol=2e-5,
        atol=2e-6,
    )
    codes[0, 0, 0, 0] = 30000
    assert torch.isnan(pool(table, codes)[0, 0, :16]).all()
