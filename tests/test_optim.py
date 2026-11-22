import pytest
import torch

from casmi.optim import Muon, polar_express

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
@pytest.mark.parametrize("shape", [(48, 96), (96, 48)])
def test_muon_matches_torch_muon(shape):
    """Three steps (momentum included) against torch.optim.Muon, wide and tall weights (the out/in factor)."""
    torch.manual_seed(0)
    p0 = torch.randn(*shape, device="cuda")
    grads = [torch.randn(*shape, device="cuda") for _ in range(3)]
    ours, ref = torch.nn.Parameter(p0.clone()), torch.nn.Parameter(p0.clone())
    kw = dict(lr=0.02, momentum=0.95, weight_decay=0.1)
    opt, ref_opt = Muon([ours], **kw), torch.optim.Muon([ref], **kw)
    for g in grads:
        ours.grad, ref.grad = g.clone(), g.clone()
        opt.step()
        ref_opt.step()
    # Both orthogonalise in bfloat16 (compiled vs eager), which moves coordinates by a few percent of the
    # update; a wrong out/in factor would be off by 30-40%.
    ours, ref = ours.detach() - p0, ref.detach() - p0
    assert (ours - ref).norm() < 0.05 * ref.norm()


@cuda
def test_normuon_trains_and_decays_cautiously():
    torch.manual_seed(0)
    x, w_true = torch.randn(512, 64, device="cuda"), torch.randn(32, 64, device="cuda")
    y = x @ w_true.T
    w = torch.nn.Parameter(torch.zeros(32, 64, device="cuda"))
    opt = Muon([w], lr=0.1, weight_decay=0.1, normuon=True)
    first = None
    for i in range(300):
        loss = (x @ w.T - y).square().mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        for g in opt.param_groups:
            g["lr"].fill_(0.1 * (1 - i / 300))
        opt.step()
    assert loss.item() < 0.05 * first
    with pytest.raises(ValueError):
        Muon([torch.nn.Parameter(torch.zeros(3, device="cuda"))])


@cuda
@pytest.mark.parametrize("shape", [(48, 96), (96, 48)])
def test_normuon_step_matches_reference(shape):
    torch.manual_seed(0)
    p0, g = torch.randn(*shape, device="cuda"), torch.randn(*shape, device="cuda")
    w = torch.nn.Parameter(p0.clone())
    w.grad = g.clone()
    lr, wd, m, b2 = 0.02, 0.5, 0.95, 0.95
    Muon([w], lr=lr, momentum=m, beta2=b2, weight_decay=wd, normuon=True).step()
    buf = (1 - m) * g
    v = polar_express(g.lerp(buf, m)).float()
    second = (1 - b2) * v.square().mean(-1, keepdim=True)
    scaled = v * second.rsqrt()  # one weight: the stack's norms are this weight's
    v = scaled * v.norm() / scaled.norm()
    mask = (v * p0) >= 0
    expected = p0 - lr * max(1, shape[0] / shape[1]) ** 0.5 * v - lr * wd * p0 * mask
    # The bf16 polar factor differs between compiled and eager by up to about 0.03 per coordinate (rms of v
    # is about 0.1), so where |v| is that small the cautious mask may flip; those coordinates are left out.
    clear = v.abs() > 0.05
    assert clear.float().mean() > 0.5
    assert torch.allclose(w.detach()[clear], expected[clear], atol=1e-3)
    # Coordinates whose update grows the weight are not decayed.
    assert 0.2 < mask.float().mean() < 0.8


@cuda
def test_muon_refuses_a_stack_whose_weights_change():
    """Two same-shape weights share a stack and its state rows; a step where one has no gradient would move the
    other onto its momentum row, so it raises (a head its loss skips needs its own optimiser)."""
    a, b = (torch.nn.Parameter(torch.randn(16, 16, device="cuda")) for _ in range(2))
    opt = Muon([a, b], lr=0.02)
    a.grad, b.grad = torch.randn_like(a), torch.randn_like(b)
    opt.step()
    a.grad, b.grad = None, torch.randn_like(b)
    with pytest.raises(RuntimeError, match="changed between steps"):
        opt.step()


@cuda
@pytest.mark.parametrize("normuon", [False, True])
def test_row_blocks_step_as_separate_matrices(normuon):
    """A fused (3d, d) weight split into 3 row blocks steps exactly as its three (d, d) blocks would as weights of
    their own (Q, K and V orthogonalised separately, each at its own shape scale)."""
    torch.manual_seed(0)
    d = 32
    p0 = torch.randn(3 * d, d, device="cuda")
    grads = [torch.randn(3 * d, d, device="cuda") for _ in range(3)]
    fused = torch.nn.Parameter(p0.clone())
    parts = [torch.nn.Parameter(p0[k * d : (k + 1) * d].clone()) for k in range(3)]
    kw = dict(lr=0.02, momentum=0.95, weight_decay=0.1, normuon=normuon)
    opt, ref = Muon([fused], blocks=3, **kw), Muon(parts, **kw)
    for g in grads:
        fused.grad = g.clone()
        for k, p in enumerate(parts):
            p.grad = g[k * d : (k + 1) * d].clone()
        opt.step()
        ref.step()
    assert torch.equal(fused.detach(), torch.cat([p.detach() for p in parts]))
    with pytest.raises(ValueError, match="row blocks"):
        Muon([torch.nn.Parameter(torch.zeros(10, 4, device="cuda"))], blocks=3)


def test_import_compiles_nothing(monkeypatch):
    """Serving imports casmi.optim through shared training code, on an older torch (the Kaggle image's 2.10) whose
    `torch.compile` lacks arguments the step uses; the step compiles on first use, never at import. The module runs
    as a private copy: reloading `casmi.optim` itself would leave every other test with a second `Muon` class."""
    import importlib.util

    import casmi.optim

    def refuse(*args, **kwargs):
        raise AssertionError("torch.compile at import")

    monkeypatch.setattr(torch, "compile", refuse)
    spec = importlib.util.spec_from_file_location("casmi_optim_import_probe", casmi.optim.__file__)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
