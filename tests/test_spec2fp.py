import torch
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.spec2fp.model import Evidence, Spec2FP, phase_features
from casmi.spec2fp.odds import bit_loss, linear_terms, log_ratio


def test_factorized_log_ratio_matches_joint_bit_score_with_formula_offset():
    prior = torch.tensor([[-2.0, 1.0, 3.0], [4.0, -1.0, 2.0]])
    residual = torch.tensor([[1.5, 2.0, -1.0], [-2.5, 1.0, 2.0]])
    bits = torch.tensor([[[1, 0, 1], [0, 0, 0]], [[1, 0, 1], [0, 0, 0]]])
    weights = torch.tensor([0.5, 2.0, 1.0])
    slope, offset = linear_terms(prior, residual, weights)
    got = log_ratio(bits, slope, offset)
    sign = bits * 2 - 1
    want = ((F.logsigmoid(sign * (prior + residual)[:, None]) -
             F.logsigmoid(sign * prior[:, None])) * weights).sum(-1)
    torch.testing.assert_close(got, want)
    assert not torch.isclose(got[0, 1], got[1, 1])


def test_posterior_loss_leaves_the_formula_only_prior_independent():
    p = torch.tensor([[0.2, .5]], requires_grad=True)
    d = torch.tensor([[.3, 1.]], requires_grad=True)
    _, post = bit_loss(p, d, torch.tensor([[0, 1]]))
    post.backward()
    assert p.grad is None
    assert d.grad is not None


def test_relative_features_match_signed_composition_difference():
    phase = torch.tensor([[[[0.2, .4], [0.3, 1.2], [0.8, -0.5]]]])
    weight = torch.tensor([[[.3, -.7], [.1, 1.1]]])
    support = torch.tensor([[True, True, False]])
    q, k = phase_features(phase, support, weight)
    diff = phase[..., :, None, :] - phase[..., None, :, :]
    want = (diff.cos() * weight[:, None, None, :, 0] + diff.sin() * weight[:, None, None, :, 1]).sum(-1)
    want = want * (support[:, None, :, None] & support[:, None, None, :])
    torch.testing.assert_close(q @ k.transpose(-1, -2), want)


def test_masked_spectrum_has_exactly_zero_score_and_contrast():
    model = Spec2FP(bits=8, adducts=2, width=32, heads=2, depth=2, bands=4)
    b, p, e = 2, 3, len(ELEMENTS)
    model.eval()
    formula = torch.ones(b, e)
    mz = torch.arange(p).float().expand(b, p) + 100
    valid = torch.tensor([[True, True, True], [False, False, False]])
    spectrum = Evidence(formula, torch.ones(b, p, e), valid, mz, mz + 10,
                        torch.ones(b, p), torch.zeros(b, p), torch.zeros(b, p, dtype=torch.long), valid)
    out = model(spectrum)
    assert torch.isfinite(out.prior).all()
    torch.testing.assert_close(out.prior[0], out.prior[1])
    assert torch.count_nonzero(out.residual[1]) == torch.count_nonzero(out.contrast[1]) == 0
    assert torch.count_nonzero(out.residual[0]) > 0
