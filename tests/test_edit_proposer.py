import torch

from casmi.edit_proposer import EditProposer, edit_loss


def _inputs():
    atoms = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4) / 10
    bonds = torch.tensor([[[0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 2, 0, 0],
                           [0, 0, 2, 0, 1, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]]], dtype=torch.uint8)
    atom_valid = torch.tensor([[True, True, True, True, True, False]])
    peaks = torch.tensor([[[.3, .9], [.8, .2], [.5, .4], [.1, .7], [0., 0.]]])
    peak_valid = torch.tensor([[True, True, True, True, False]])
    delta = torch.zeros(1, 3)
    actions = torch.tensor([[[0, 0, 1, 3, 4], [0, 0, -1, 3, 4], [0, 0, 1, 4, 3],
                             [1, 2, 3, -1, -1], [-1, -1, -1, -1, -1]]], dtype=torch.int16)
    action_valid = torch.tensor([[True, True, True, True, False]])
    return atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid


def _model(*, spectral=True):
    torch.manual_seed(7)
    return EditProposer(4, 2, 3, 2, width=16, heads=4, spectral=spectral)


def test_atom_action_and_peak_permutations_preserve_corresponding_logits():
    model = _model()
    atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid = _inputs()
    atom_order = torch.tensor([5, 3, 2, 4, 0, 1])
    action_order = torch.tensor([4, 3, 0, 2, 1])
    peak_order = torch.tensor([4, 2, 1, 0, 3])
    reindexed = actions[:, action_order].clone()
    ends = reindexed[..., 1:].long()
    reindexed[..., 1:] = torch.where(ends >= 0, atom_order.argsort()[ends], -1)
    permuted = model(atoms[:, atom_order], bonds[:, atom_order][:, :, atom_order], atom_valid[:, atom_order],
                     peaks[:, peak_order], peak_valid[:, peak_order], delta, reindexed, action_valid[:, action_order])
    torch.testing.assert_close(permuted, model(*_inputs())[:, action_order])


def test_equal_switch_representations_and_directional_tail_roles():
    model = _model()
    atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid = _inputs()
    logits = model(atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid)
    rewritten = actions.clone()
    # Both old and new pairs stay fixed, including for the hydrogen switch.
    rewritten[:, 0] = actions[:, 0, [0, 2, 1, 4, 3]]
    rewritten[:, 1] = actions[:, 1, [0, 3, 4, 1, 2]]
    rewritten[:, 3] = actions[:, 3, [0, 2, 1, 3, 4]]
    alternative = model(atoms, bonds, atom_valid, peaks, peak_valid, delta, rewritten, action_valid)
    torch.testing.assert_close(alternative[:, :3], logits[:, :3])
    assert not torch.isclose(alternative[:, 3], logits[:, 3]).item()


def test_padding_masks_poisoned_inputs_and_split_forward_agrees():
    model = _model()
    atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid = _inputs()
    expected = model(atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid)
    atoms[:, -1] = torch.nan
    peaks[:, -1] = torch.nan
    bonds[:, -1, :] = 99
    bonds[:, :, -1] = 99
    actions[:, -1] = 127
    encoded = model.encode(atoms, bonds, atom_valid, peaks, peak_valid, delta)
    torch.testing.assert_close(model.score_actions(encoded, bonds, actions, action_valid), expected)
    assert torch.isfinite(expected[action_valid]).all()
    assert torch.isneginf(expected[~action_valid]).all()


def test_spectral_effect_ignores_unavailable_peaks_and_structure_only_has_no_peak_gradient():
    inputs = _inputs()
    atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid = inputs
    model, structural = _model(), _model(spectral=False)
    base = structural(*inputs)
    empty = torch.zeros_like(peak_valid)
    torch.testing.assert_close(model(atoms, bonds, atom_valid, peaks, empty, delta, actions, action_valid), base)
    changed = (peaks + torch.tensor([.9, 1.3])).requires_grad_()
    conditioned = model(atoms, bonds, atom_valid, changed, peak_valid, delta, actions, action_valid)
    delta_logits = conditioned[action_valid] - model(*inputs)[action_valid]
    assert not torch.allclose(delta_logits.diff(), torch.zeros(3))
    conditioned[action_valid].sum().backward()
    assert torch.count_nonzero(changed.grad[peak_valid]) > 0
    assert torch.count_nonzero(changed.grad[~peak_valid]) == 0
    structural.zero_grad()
    changed.grad = None
    observed = structural(atoms, bonds, atom_valid, changed, peak_valid, delta, actions, action_valid)
    torch.testing.assert_close(observed, base)
    observed[action_valid].sum().backward()
    assert changed.grad is None


def test_edit_loss_scores_the_union_of_witnesses_and_ignores_padding():
    logits = torch.tensor([[1., 2., 3., -torch.inf], [0., 1., -torch.inf, -torch.inf]], requires_grad=True)
    positive = torch.tensor([[True, False, True, False], [True, True, False, False]])
    probability = logits.softmax(dim=1).masked_fill(~positive, 0).sum(1)
    actual = edit_loss(logits, positive)
    torch.testing.assert_close(actual, -probability.log().mean())
    torch.testing.assert_close(actual, edit_loss(logits + 512, positive))
    actual.backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~logits.isfinite()] == 0).all()
