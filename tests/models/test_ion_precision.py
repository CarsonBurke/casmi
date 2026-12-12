import torch

from casmi.models.inverse.ion_precision import Competition, reweight


def test_woodbury_and_gradient():
    d = torch.randn(2, 3, 4, 9, dtype=torch.float64, requires_grad=True)
    w = torch.randn(2, 4, dtype=torch.float64, requires_grad=True).softmax(-1)
    x = torch.randn(2, 3, 9, dtype=torch.float64, requires_grad=True).softmax(-1)
    centered = d - (d * w[:, None, :, None]).sum(2, keepdim=True)
    a = centered * w.sqrt()[:, None, :, None] * x.sqrt()[:, :, None]
    cov = a.mT @ a + torch.eye(9)
    expected = x.sqrt() * torch.linalg.solve(cov, x.sqrt().unsqueeze(-1)).squeeze(-1)
    got = reweight(d, w, x)
    torch.testing.assert_close(got, expected)
    for actual, ref in zip(
        torch.autograd.grad(got.sum(), (d, w, x)), torch.autograd.grad(expected.sum(), (d, w, x)), strict=True
    ):
        torch.testing.assert_close(actual, ref)


def test_masks_equivariance_and_repeated_readings():
    net = Competition()
    field = torch.randn(2, 5, 7, 8, requires_grad=True)
    probe = torch.randn(2, 7, 4, 32)
    influence = torch.randn(2, 7, 4).softmax(1)
    score = torch.randn(2, 5, requires_grad=True)
    live = torch.tensor([[True, False, True, True, False], [False] * 5])
    out = torch.stack(net(field, probe, influence, score, live, True))
    ix = torch.tensor([2, 0, 3])
    small = torch.stack(
        net(field[:, ix].flip(2), probe.flip(1), influence.flip(1), score[:, ix], live[:, ix], True)
    )
    torch.testing.assert_close(out[:, :, ix], small)
    repeat = torch.stack(
        net(
            field.repeat_interleave(2, 2),
            probe.repeat_interleave(2, 1),
            influence.repeat_interleave(2, 1) / 2,
            score,
            live,
            True,
        )
    )
    torch.testing.assert_close(out[:3], repeat[:3])
    out[:, 0, ix].sum().backward()
    assert torch.isfinite(score.grad).all() and torch.isfinite(field.grad).all()
    assert not field.grad[~live].any()
