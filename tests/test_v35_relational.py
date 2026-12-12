"""Conservation and information-flow checks on the entire relation reader."""

import pytest
import torch

from casmi.v35.relational import ARMS, Relation


def grid():
    rng = torch.Generator().manual_seed(241)
    x = torch.randn(2, 5, 9, 16, dtype=torch.float64, generator=rng)
    g = torch.randn(2, 5, 4, dtype=torch.float64, generator=rng)
    w = torch.rand(2, 9, dtype=torch.float64, generator=rng)
    w[0, 6:] = 0
    w[1] = 0
    valid = torch.tensor([[True, True, False, True, False], [True] * 5])
    return x, g, w, valid


@pytest.mark.parametrize("arm", ARMS)
def test_complete_grid_axes_can_be_permuted_and_padded(arm):
    torch.manual_seed(91)
    model = Relation(arm).double()
    with torch.no_grad():
        model.recycle.weight.fill_diagonal_(0.2)
    x, g, w, valid = grid()
    expected = model(x, g, w, valid)
    assert expected.isneginf().equal(~valid)
    assert expected[valid].isfinite().all()
    x[~valid] = float("nan")
    x[:, :, 6:] = float("nan")
    g[~valid] = float("nan")
    k = [1, 4, 0, 2, 3]
    p = [6, 3, 1, 2, 5, 0, 4, 7, 8]
    actual = model(x[:, k][:, :, p], g[:, k], w[:, p], valid[:, k])
    torch.testing.assert_close(actual, expected[:, k], rtol=1e-12, atol=1e-12)
    # A zero-ion observation must still vote, with no information from padding.
    torch.testing.assert_close(
        model(x[1:, :, :0], g[1:], w[1:, :0], valid[1:]), expected[1:], rtol=1e-12, atol=1e-12
    )
    # Removing padded candidates and peaks leaves the same answer.
    ids = valid[0]
    actual = model(x[:1, ids, :6], g[:1, ids], w[:1, :6], valid[:1, ids])
    torch.testing.assert_close(actual, expected[:1, ids], rtol=1e-12, atol=1e-12)


def test_recycling_starts_as_identity_and_uses_only_final_pass_gradient():
    torch.manual_seed(32)
    model = Relation("recycled").double()
    paired = Relation("paired").double()
    paired.load_state_dict(model.state_dict())
    x, g, w, valid = grid()
    seen = []
    hook = model.factors.register_forward_hook(lambda layer, inp, out: seen.append(out.requires_grad))
    y = model(x, g, w, valid)
    hook.remove()
    assert seen == [False, True]
    assert torch.equal(y, paired(x, g, w, valid))
    y[valid].sum().backward()
    assert model.recycle.weight.grad.abs().sum() > 0
    assert model.factors.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.recycle.weight.fill_diagonal_(0.5)
    assert not torch.equal(model(x, g, w, valid), y)


def test_real_ion_has_a_gradient_but_padding_does_not():
    torch.manual_seed(90)
    model = Relation("paired").double()
    x, g, w, valid = grid()
    x.requires_grad_()
    model(x, g, w, valid)[0, 0].backward()
    # A rival can change this candidate's rank via its evidence, even
    # without a direct loss or a separate truth label on that rival.
    assert x.grad[0, 1].abs().sum() > 0
    assert x.grad[~valid].count_nonzero() == 0
    assert x.grad[:, :, 6:].count_nonzero() == 0
    assert x.grad[1].count_nonzero() == 0
