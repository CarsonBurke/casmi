import torch

from casmi.chem import ELEMENTS
from casmi.spec2fp.model import Evidence, SharedSpec2FP
from casmi.spec2fp.odds import linear_terms, list_logits, null_moments


def test_shared_prior_is_same_network_on_formula_token_and_empty_score_zero():
    model = SharedSpec2FP(8, 1, width=32, heads=2, depth=2, bands=4, contrast=16)
    n = len(ELEMENTS)
    valid = torch.tensor([[True, True], [False, False]])
    mz = torch.tensor([[15., 13.], [99., 42.]])
    evidence = Evidence(torch.ones(2, n), torch.zeros(2, 2, n), valid, mz, mz + 12, mz / 200,
                        torch.zeros_like(mz), torch.zeros_like(mz, dtype=torch.long), valid)
    result = model(evidence)
    empty = evidence._replace(valid=torch.zeros_like(valid))
    tokens, counts, annotated, mask = model.tokens(empty)
    for block in model.blocks:
        tokens = block(tokens, counts, annotated, mask)
    reference = model.bits(model.norm(tokens[:, 0]))
    torch.testing.assert_close(result.prior, reference)
    torch.testing.assert_close(result.prior[0], result.prior[1])
    assert result.residual[1].count_nonzero() == result.contrast[1].count_nonzero() == 0
    slope, intercept = linear_terms(result.prior, result.residual)
    assert slope[1].count_nonzero() == intercept[1].count_nonzero() == 0


def test_direct_ranking_gradient_only_touches_discriminating_valid_bits():
    bits = torch.tensor([[[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1]]])
    valid = torch.tensor([[True, True, False]])
    d = torch.tensor([[8., 2., -4., 20.]], requires_grad=True)
    weights = torch.tensor([3., 1., 2., 1.])
    score = list_logits(bits, d, weights, valid)
    want = torch.tensor([[0., -10. / (1 + 1 + 4)**.5, 0.]])
    torch.testing.assert_close(score, want)
    score[0, 1].backward()
    assert d.grad[0, 0] == d.grad[0, 3] == 0
    assert d.grad[0, 1] != 0 and d.grad[0, 2] != 0


def test_null_moments_scale_only_across_formulas():
    q = torch.zeros((1, 2))
    slope = torch.tensor([[2., -4.]])
    mean, scale = null_moments(q, slope)
    torch.testing.assert_close(mean, torch.tensor([-1.]))
    torch.testing.assert_close(scale, torch.tensor([6.**-.5]))
