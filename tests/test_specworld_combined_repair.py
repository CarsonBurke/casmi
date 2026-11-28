import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.specworld.combined_repair import CombinedRepair, _progress
from casmi.specworld.seeded_bridge import SeededBridge


def _fixture():
    model = CombinedRepair(SeededBridge(width=16, pair_width=8, layers=1, heads=4, triangle_rank=2,
                                       max_atoms=8, spec_dim=8, posterior_bits=8))
    elements = torch.tensor([[6, 6, 8, 0], [6, 6, 8, 0]])
    formula = torch.zeros(2, len(ELEMENTS))
    formula[:, ELEMENT_INDEX["H"]] = 6
    bonds = torch.zeros(2, 4, 4, dtype=torch.long)
    bonds[:, 0, 1] = bonds[:, 1, 0] = bonds[:, 1, 2] = bonds[:, 2, 1] = 1
    charges = torch.full((2, 4), 2, dtype=torch.long)
    hydrogen = torch.tensor([[3, 2, 1, 0], [3, 1, 1, 0]])
    condition = model.condition(elements, formula, seed_bonds=bonds, seed_charges=charges,
                                seed_elements=elements, seed_hydrogens=hydrogen)
    return model, condition, bonds, charges


def test_keep_routes_the_whole_seed_and_incomplete_rows_always_repair():
    model, condition, bonds, charges = _fixture()
    assert condition.complete.tolist() == [True, False]
    assert torch.isfinite(model.keep_score(condition)[0])
    assert model.keep_score(condition)[1].isposinf()
    out = model.sample(condition, draws=2, thresholds=torch.inf, return_details=True,
                       generator=torch.Generator().manual_seed(17))
    assert out.keep.tolist() == [True, False]
    assert out.bonds.shape == (2, 2, 4, 4, 4)
    torch.testing.assert_close(out.bonds[0, :, :3, :3].argmax(-1), bonds[0, :3, :3].expand(2, -1, -1))
    torch.testing.assert_close(out.charges[0, :, :3].argmax(-1), charges[0, :3].expand(2, -1))
    torch.testing.assert_close(out.bonds[1], out.repair_bonds[1])
    torch.testing.assert_close(out.bonds, out.bonds.transpose(2, 3))


def test_loss_uses_self_fed_states_and_updates_both_heads(monkeypatch):
    model, condition, bonds, charges = _fixture()
    target = bonds.clone()
    target[1, 0, 1] = target[1, 1, 0] = 0
    target[1, 0, 2] = target[1, 2, 0] = 1
    calls = []
    real_field = model._field

    def tracked(b, c, seed):
        calls.append((torch.is_grad_enabled(), _progress(b, c, seed)))
        return real_field(b, c, seed)

    monkeypatch.setattr(model, "_field", tracked)
    loss, metrics = model.training_loss(target, charges, condition)
    assert torch.isfinite(loss) and all(torch.isfinite(value) for value in metrics)
    assert [grad for grad, _ in calls] == [False, False, True]
    assert calls[0][1].eq(0).all()
    loss.backward()
    for layer in (model.bond_change.net[-1], model.graph_change[-1], model.field.bond_out[-1]):
        assert layer.weight.grad.abs().sum() > 0
    changed = condition.field.bonds.clone()
    changed[0, 0, 2] = changed[0, 2, 0] = 1
    assert _progress(changed, condition.field.charges, condition.field)[0] > 0
