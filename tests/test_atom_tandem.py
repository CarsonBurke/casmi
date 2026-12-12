import torch

from scripts.discovery.atom_tandem import Competition, outputs


def test_expert_offset_only():
    net = Competition()
    live = torch.tensor([[True, True, False], [True, True, True]])
    x = torch.randn(2, 3, 7, 8, requires_grad=True)
    probe = torch.randn(2, 7, 4, 32)
    inf = torch.randn(2, 7, 4).softmax(1)
    prior = torch.randn(2, 3)
    expert = torch.randn_like(prior)
    raw = (prior, prior, *net(x, probe, inf, prior, live, True))
    a, b = (torch.stack(outputs(raw, t, live)) for t in [expert, expert + 1])
    torch.testing.assert_close(a[:2], b[:2])
    torch.testing.assert_close((b - a)[2:, live], torch.ones_like(b[2:, live]))
    assert (a[:, ~live] == -1e6).all()
    torch.testing.assert_close(a[3, live], expert[live])
    a[2, live].sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[live].abs().sum() > 0 and not x.grad[~live].any()
