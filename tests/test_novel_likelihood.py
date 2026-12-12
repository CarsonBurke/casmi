import torch

from casmi.inverse import novel_likelihood as law


def test_posterior_is_the_gradient_target_of_the_observed_likelihood():
    live = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    hit = torch.tensor([[1, 1, 0], [0, 1, 0]], dtype=torch.bool)
    site = -torch.tensor([[1.0, 3.0, 2.0], [2.0, 1.0, 1.0]]).log()
    uniform, odds = law.masks(hit, site)
    z = torch.zeros((len(law.ARMS), 2, 3), requires_grad=True)
    target = law.response(z, uniform, odds)
    torch.testing.assert_close(target[:, 1, :], hit[1].float().expand(6, -1))
    torch.testing.assert_close(target[2, 0], torch.tensor([0.75, 0.25, 0.0]))
    loss = law.likelihood(z, live, uniform, odds)
    torch.testing.assert_close(loss[2, 0], torch.tensor(9 / 4).log())
    observed = torch.autograd.grad(loss.sum(), z)[0]
    torch.testing.assert_close(observed, z.masked_fill(~live, -torch.inf).softmax(-1) - target)


def test_regularized_fit_and_covariate_mask():
    live = torch.ones((10, 7), dtype=torch.bool)
    live[:, 6] = False
    hit = torch.zeros_like(live)
    hit[:, 2] = True
    hit[:4, 3] = True
    x = torch.arange(10 * 7 * 8).reshape(10, 7, 8).float().cos()
    x[:, :, 0] = hit
    site = -torch.arange(1.0, 8.0).log()[None].expand(10, -1)
    indexed = torch.arange(10) % 2 == 1
    with torch.inference_mode():
        theta, report = law.train(x, live, hit, site, indexed)
    assert (theta[:, 0] > 0).all()
    assert torch.equal(theta[3, -4:], torch.zeros_like(theta[3, -4:]))
    assert all(b < a for a, b in zip(report["trace"][0], report["trace"][1], strict=True))
