import numpy as np
import torch

from casmi.chem import ELEMENTS
from casmi.spec2fp.odds import linear_terms, log_ratio
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.substructure import SubstructureTrunk, acquisition_features, unpack_bits


def test_packed_msbf_bits_and_centered_odds():
    packed = torch.tensor([[129], [64], [254]], dtype=torch.uint8)
    bits = unpack_bits(packed)
    np.testing.assert_array_equal(bits, np.unpackbits(packed.numpy(), axis=-1))
    prior = torch.randn(2, 8)
    residual = torch.randn(2, 8)
    reference = torch.randn(2, 8)
    logits = prior + residual - reference
    slope, offset = linear_terms(prior, residual - reference)
    got = log_ratio(bits, slope, offset)
    expected = (torch.distributions.Bernoulli(logits=logits[:, None]).log_prob(bits[None].float())
                - torch.distributions.Bernoulli(logits=prior[:, None]).log_prob(bits[None].float())).sum(-1)
    torch.testing.assert_close(got, expected)
    assert torch.equal(got.argsort(-1), (slope @ bits.float().T).argsort(-1))


def test_analog_bce_is_masked_and_supervises_spectrum():
    cfg = SpecWorldConfig(d_model=32, n_heads=4, spec_layers=1, d_slot=8, dropout=0.)
    model = SubstructureTrunk(cfg, n_adducts=2, bits=8)
    spec = SpecAnalogBatch(
        torch.tensor([[40., 72.], [41., 75.]]), torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.long),
        torch.ones(2, 2, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.long), torch.full((2, 1, 3), 20.),
        torch.full((2, 1), 100.), torch.ones(2, 1, dtype=torch.long),
        torch.tensor([[[40., 72.]], [[41., 75.]]]), torch.ones(2, 1, 2),
        torch.full((2, 1), 100.), torch.tensor([[False], [True]]),
        analog_adduct=torch.zeros(2, 1, dtype=torch.long),
    )
    formula = torch.ones(2, len(ELEMENTS))
    absent = torch.zeros(2, 1, 8)
    changed = torch.ones_like(absent)
    _, prior, null = model(spec, formula, absent)
    _, _, transfer = model(spec, formula, changed)
    torch.testing.assert_close(transfer[0], null[0])
    assert not torch.allclose(transfer[1], null[1])
    nuisance = acquisition_features(formula, spec, 2)
    assert torch.isfinite(nuisance).all()
    posterior_loss = torch.nn.functional.binary_cross_entropy_with_logits(prior.detach() + transfer, formula[:, :8])
    posterior_loss.backward()
    assert model.prior[0].weight.grad is None
    assert model.peak_proj.weight.grad.abs().sum() > 0
    assert model.donor_structure.weight.grad.abs().sum() > 0
