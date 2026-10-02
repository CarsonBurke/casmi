import pytest
import torch

from casmi.optim import NorMuon, polar_express

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("shape", [(64, 256), (256, 64), (128, 128)])
def test_polar_express_orthogonalises(shape):
    g = torch.randn(*shape, device="cuda")
    s = torch.linalg.svdvals(torch.compile(polar_express)(g).float())
    # The bulk of the spectrum is pushed to about 1 (a random square matrix's few near-zero singular
    # values stay small after 5 iterations, as with Newton-Schulz).
    assert ((s > 0.7) & (s < 1.25)).float().mean() > 0.95 and s.max() < 1.25


@cuda
def test_normuon_trains_and_decays_cautiously():
    torch.manual_seed(0)
    x, w_true = torch.randn(512, 64, device="cuda"), torch.randn(32, 64, device="cuda")
    y = x @ w_true.T
    w = torch.nn.Parameter(torch.zeros(32, 64, device="cuda"))
    opt = NorMuon([w], lr=0.05, weight_decay=0.1)
    first = None
    for i in range(300):
        loss = (x @ w.T - y).square().mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        for g in opt.param_groups:
            g["lr"] = 0.05 * (1 - i / 300)
        opt.step()
    assert loss.item() < 0.05 * first
    with pytest.raises(ValueError):
        NorMuon([torch.nn.Parameter(torch.zeros(3, device="cuda"))])


@cuda
def test_normuon_step_matches_reference():
    torch.manual_seed(0)
    p0, g = torch.randn(48, 96, device="cuda"), torch.randn(48, 96, device="cuda")
    w = torch.nn.Parameter(p0.clone())
    w.grad = g.clone()
    lr, wd, m, b2 = 0.02, 0.5, 0.95, 0.95
    NorMuon([w], lr=lr, momentum=m, beta2=b2, weight_decay=wd).step()
    buf = (1 - m) * g
    v = polar_express(g.lerp(buf, m)).float()
    second = (1 - b2) * v.square().mean(-1, keepdim=True)
    scaled = v * second.rsqrt()  # one weight: the stack's norms are this weight's
    v = scaled * v.norm() / scaled.norm()
    mask = (v * p0) >= 0
    expected = p0 - lr * (96 / 48) ** 0.5 * v - lr * wd * p0 * mask
    # The bf16 polar factor differs between compiled and eager by up to about 0.03 per coordinate (rms of v
    # is about 0.1), so where |v| is that small the cautious mask may flip; those coordinates are left out.
    clear = v.abs() > 0.05
    assert clear.float().mean() > 0.5
    assert torch.allclose(w.detach()[clear], expected[clear], atol=1e-3)
    # Coordinates whose update grows the weight are not decayed.
    assert 0.2 < mask.float().mean() < 0.8
