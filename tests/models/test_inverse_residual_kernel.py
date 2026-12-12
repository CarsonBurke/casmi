"""Membership and assembly corner cases for the conditional site residual."""

import pytest
import torch
import torch.utils._triton  # Register the cache reset in the shared GPU fixture.

from casmi.inverse.residual_kernel import VOCAB, moments, moments_reference, sum_sites, sum_sites_reference


def _tiny():
    codes = torch.zeros(3, 4, 48, 4, dtype=torch.int16)
    codes[0, 0, 47, 1] = 7
    codes[0, 0, 3, 1] = 8
    codes[0, 0, 3, 3] = VOCAB - 1
    codes[0, 1, 0, 3] = VOCAB - 1
    codes[0, 3, 47, 1] = 7
    codes[1, 0, 0, 1] = 9
    probs = torch.tensor([[0.75, 0.25, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    choice = torch.tensor([3, 4, 4])
    return codes, probs, choice


def test_uniform_includes_zero_mass_and_miss_has_no_selection():
    x = moments(*_tiny())
    assert x.shape == (3, VOCAB, 3) and x.is_contiguous() and x.dtype == torch.float32
    expected = torch.zeros_like(x)
    expected[0, 7] = torch.tensor([0.75, 2 / 3, 1])
    expected[0, 8] = torch.tensor([0.75, 1 / 3, 0])
    expected[0, -1] = torch.tensor([1.0, 2 / 3, 0])
    expected[1, 9] = torch.tensor([1.0, 1, 0])
    torch.testing.assert_close(x, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sum_by_radius_in_fp32_and_padding_row_never_contributes(dtype):
    codes, *_ = _tiny()
    tab = torch.full((3, VOCAB, 8), torch.nan, dtype=dtype)
    tab[0, 7] = 512
    tab[0, 8] = 1
    tab[0, -1] = -2
    tab[1, 9] = torch.arange(8)
    x = sum_sites(codes, tab)
    assert x.shape == (3, 4, 4, 8) and x.is_contiguous() and x.dtype == torch.float32
    expected = torch.zeros_like(x)
    expected[0, 0, 1] = 513
    expected[0, 0, 3] = -2
    expected[0, 1, 3] = -2
    expected[0, 3, 1] = 512
    expected[1, 0, 1] = torch.arange(8)
    torch.testing.assert_close(x, expected)


def test_joint_candidate_and_choice_permutation():
    codes, prob, choice = _tiny()
    perm = torch.tensor([1, 0, 3, 2])
    moved = moments(codes[:, perm].flip(2), prob[:, perm], torch.tensor([2, 4, 4]))
    torch.testing.assert_close(moments(codes, prob, choice), moved)


def test_shape_and_type_contracts():
    codes, prob, choice = _tiny()
    tab = torch.empty(3, VOCAB, 8)
    for bad in (codes.long(), codes.transpose(2, 3), codes[:, :0], codes[:, :2]):
        with pytest.raises(ValueError):
            moments(bad, prob, choice)
    for bad in (tab.half(), tab[..., :4], tab[:1]):
        with pytest.raises(ValueError):
            sum_sites(codes, bad)
    for p, c in ((prob.double(), choice), (prob, choice.int()), (prob, choice + 1)):
        with pytest.raises(ValueError):
            moments(codes, p, c)
    for outside in (-1, VOCAB):
        codes[0, 0, 0, 0] = outside
        with pytest.raises(ValueError):
            moments(codes, prob, choice)


@pytest.mark.parametrize("k", [41, 128])
@pytest.mark.gpu
def test_cuda_membership_and_sum(k):
    b = 6
    codes = torch.zeros((b, k, 48, 4), dtype=torch.int16, device="cuda")
    marks = [0, 7, 8, 15, 23, 31, 32, k - 1]
    codes[:, marks, 3, 0] = 10
    codes[:, :, 4, 1] = torch.arange(k, device="cuda") + 100
    codes[:, :, 0, 1] = 2
    codes[:, :, 47, 3] = VOCAB - 1
    codes[1, 5] = 0
    codes[2] = 0
    prob = torch.arange(k, device="cuda").float().repeat(b, 1)
    prob[1, 5] = 0
    prob = prob / prob.sum(-1, keepdim=True)
    prob[2] = 0
    choice = torch.tensor([31, 32, k, k - 1, 0, k], device="cuda")
    got = moments(codes, prob, choice)
    want = moments_reference(codes, prob, choice)
    torch.testing.assert_close(got, want, rtol=2e-6, atol=1e-7)
    assert torch.equal(got, moments(codes, prob, choice))
    assert torch.equal(got[..., 2], want[..., 2])
    assert torch.equal(got[:, 10, 2], torch.tensor([1, 1, 0, 1, 1, 0], device="cuda"))
    assert torch.isfinite(got).all()
    assert not got[2].any() and not got[:, 0].any()
    for dtype in (torch.float32, torch.bfloat16):
        table = torch.randn(b, VOCAB, 8, device="cuda", dtype=dtype)
        table[:, 0] = torch.nan
        actual = sum_sites(codes, table)
        torch.testing.assert_close(actual, sum_sites_reference(codes, table))
        assert torch.equal(actual, sum_sites(codes, table))
    codes[0, 0, 2, 0] = VOCAB
    assert torch.isnan(moments(codes, prob, choice)[0, 0, 0])
    assert torch.isnan(sum_sites(codes, table)[0, 0, 0]).all()
