import torch

from casmi.chem import ELEMENTS
from casmi.specworld.fixed_point_bridge import FixedPointBridge, _gated
from casmi.specworld.seeded_bridge import SeededBridge


def test_keep_is_a_fixed_point_even_when_an_alternative_is_favored():
    replacement = torch.tensor([[0., 9., 5., 2.], [0., 9., 5., 2.], [0., 9., 5., 2.]])
    seed = torch.tensor([0, 0, 4])
    scores = torch.tensor([.25, .26, -100.])
    logits = _gated(replacement, scores, seed, threshold=.25)
    assert logits.argmax(-1).tolist() == [0, 1, 1]
    encoded = _gated(replacement, scores, logits.argmax(-1), threshold=1.)
    assert torch.equal(logits.argmax(-1), encoded.argmax(-1))


def test_inference_uses_no_time_input_and_supervision_reaches_both_heads(monkeypatch):
    field = SeededBridge(width=16, pair_width=8, layers=1, heads=4, triangle_rank=2,
                         max_atoms=8, spec_dim=8, posterior_bits=8)
    model = FixedPointBridge(field).train()

    def fail_on_time(*_):
        raise AssertionError("inference called the archived timestep encoder")

    monkeypatch.setattr(field.time, "forward", fail_on_time)
    assert not field.training
    elements = torch.tensor([[6, 6, 8, 0], [6, 6, 8, 0]])
    formulas = torch.zeros(2, len(ELEMENTS))
    charges = torch.tensor([[2, 2, 2, 0], [2, 2, 2, 0]])
    bonds = torch.zeros(2, 4, 4, dtype=torch.long)
    bonds[:, 0, 1] = bonds[:, 1, 0] = 1
    observed = torch.ones_like(bonds, dtype=torch.bool)
    observed[1, 0, 2] = observed[1, 2, 0] = False
    condition = model.condition(elements, formulas, seed_bonds=bonds, seed_charges=charges, observed_pairs=observed)
    features = model.features(condition)
    pred_charges, pred_bonds = model.predict(features, condition, thresholds=10.)
    assert torch.equal(pred_charges[0, :3].argmax(-1), charges[0, :3])
    assert torch.equal(pred_bonds[0, :3, :3].argmax(-1), bonds[0, :3, :3])
    assert torch.equal(pred_bonds, pred_bonds.transpose(1, 2))
    assert model.change_scores(features, condition)[1][1, 0, 2].isneginf()

    target_bonds = bonds.clone()
    target_bonds[0, 0, 1] = target_bonds[0, 1, 0] = 2
    target_bonds[1, 0, 2] = target_bonds[1, 2, 0] = 1
    target_charges = charges.clone()
    target_charges[0, 1] = 3
    loss = model.loss(features, condition, target_bonds, target_charges)
    assert loss.isfinite()
    loss.backward()
    for head in model.head.values():
        assert head.change.weight.grad.abs().sum() > 0
        assert head.replacement.weight.grad.abs().sum() > 0
    assert all(weight.grad is None for weight in field.parameters())
