import pytest
import torch

from casmi.nn.optim import Muon, polar_express

cuda = pytest.mark.gpu


@cuda
@pytest.mark.parametrize("shape", [(64, 256), (256, 64), (128, 128)])
def test_polar_express_orthogonalises(shape):
    g = torch.randn(*shape, device="cuda")
    s = torch.linalg.svdvals(torch.compile(polar_express)(g).float())
    assert ((s > 0.7) & (s < 1.25)).float().mean() > 0.95 and s.max() < 1.25


@cuda
@pytest.mark.parametrize("shape", [(48, 96), (96, 48)])
def test_muon_matches_torch_muon(shape):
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
    red_dim = -1 if shape[0] >= shape[1] else -2
    second = (1 - b2) * v.square().mean(red_dim, keepdim=True)
    scaled = v * second.rsqrt()
    v = scaled * v.norm() / scaled.norm()
    mask = (v * p0) >= 0
    expected = p0 - lr * max(1, shape[0] / shape[1]) ** 0.5 * v - lr * wd * p0 * mask
    clear = v.abs() > 0.05
    assert clear.float().mean() > 0.5
    assert torch.allclose(w.detach()[clear], expected[clear], atol=1e-3)
    assert 0.2 < mask.float().mean() < 0.8


@cuda
def test_muon_refuses_a_stack_whose_weights_change():
    a, b = (torch.nn.Parameter(torch.randn(16, 16, device="cuda")) for _ in range(2))
    opt = Muon([a, b], lr=0.02)
    a.grad, b.grad = torch.randn_like(a), torch.randn_like(b)
    opt.step()
    a.grad, b.grad = None, torch.randn_like(b)
    with pytest.raises(RuntimeError, match="changed between steps"):
        opt.step()


@cuda
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("normuon", [False, True])
def test_row_blocks_step_as_separate_matrices(normuon, stacked):
    torch.manual_seed(0)
    d = 32
    p0 = [torch.randn(3 * d, d, device="cuda") for _ in range(2)]
    grads = [[torch.randn(3 * d, d, device="cuda") for _ in range(2)] for _ in range(3)]
    fused = [torch.nn.Parameter(w.clone()) for w in p0]
    parts = [torch.nn.Parameter(w[k * d : (k + 1) * d].clone()) for w in p0 for k in range(3)]
    kw = dict(lr=0.02, momentum=0.95, weight_decay=0.1, normuon=normuon)
    opt, ref = Muon(fused, blocks=3, stacked=stacked, **kw), Muon(parts, **kw)
    for gs in grads:
        for p, g in zip(fused, gs, strict=True):
            if stacked:
                p.grad.copy_(g)
            else:
                p.grad = g.clone()
        for p, g in zip(parts, (g[k * d : (k + 1) * d] for g in gs for k in range(3)), strict=True):
            p.grad = g.clone()
        opt.step()
        ref.step()
    assert torch.equal(torch.cat([p.detach() for p in fused]), torch.cat([p.detach() for p in parts]))
    with pytest.raises(ValueError, match="row blocks"):
        Muon([torch.nn.Parameter(torch.zeros(10, 4, device="cuda"))], blocks=3, stacked=stacked)


@pytest.mark.parametrize("module", ["casmi.nn.optim", "casmi.nn.training"])
def test_import_compiles_nothing(monkeypatch, module):
    import importlib
    import importlib.util

    path = importlib.import_module(module).__file__

    def refuse(*args, **kwargs):
        raise AssertionError("torch.compile at import")

    monkeypatch.setattr(torch, "compile", refuse)
    spec = importlib.util.spec_from_file_location(f"{module.replace('.', '_')}_import_probe", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _stack_fixture(stacked: bool, normuon: bool):
    torch.manual_seed(0)
    shapes = [(48, 96), (96, 48), (48, 96), (32, 32), (96, 48), (48, 96)]
    ps = [torch.nn.Parameter(torch.randn(*s, device="cuda")) for s in shapes]
    groups = [{"params": ps[:4]}, {"params": ps[4:], "lr": 0.01}]
    return ps, Muon(groups, lr=0.02, weight_decay=0.1, normuon=normuon, stacked=stacked)


@cuda
@pytest.mark.parametrize("normuon", [False, True])
def test_stacked_muon_is_bitwise_the_gathering_one(normuon):
    runs = [_stack_fixture(stacked, normuon) for stacked in (False, True)]
    for p in runs[0][0]:
        p.grad = torch.zeros_like(p)
    gen = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(4):
        grads = [torch.randn(p.shape, device="cuda", generator=gen) for p in runs[0][0]]
        for ps, opt in runs:
            for p, g in zip(ps, grads, strict=True):
                p.grad.copy_(g)
            opt.step()
    (a, oa), (b, ob) = runs
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    for x, y in zip(a, b, strict=True):
        sa, sb = oa.state[x], ob.state[y]
        assert sa.keys() == sb.keys()
        for k in sa:
            assert torch.equal(sa[k], sb[k])
    ps, opt = runs[1]
    assert ps[0].untyped_storage().data_ptr() == ps[2].untyped_storage().data_ptr()


@cuda
def test_stacked_muon_survives_backward_and_zero_grad_and_refuses_replaced_grads():
    ps, opt = _stack_fixture(True, True)
    x = torch.randn(8, 96, device="cuda")
    ptrs = [p.grad.data_ptr() for p in ps]
    (x @ ps[0].T).square().sum().backward()
    assert [p.grad.data_ptr() for p in ps] == ptrs and ps[0].grad.abs().sum() > 0 and ps[2].grad.abs().sum() == 0
    opt.step()
    opt.zero_grad()
    assert [p.grad.data_ptr() for p in ps] == ptrs and all(p.grad.abs().sum() == 0 for p in ps)
    ps[1].grad = torch.zeros_like(ps[1])
    with pytest.raises(RuntimeError, match="no longer"):
        opt.step()
    frozen = torch.nn.Parameter(torch.zeros(8, 8, device="cuda"), requires_grad=False)
    with pytest.raises(ValueError, match="frozen"):
        Muon([frozen], stacked=True)
    opt = _stack_fixture(True, False)[1]
    opt.add_param_group({"params": [torch.nn.Parameter(torch.zeros(8, 8, device="cuda"))]})
    with pytest.raises(RuntimeError, match="added after construction"):
        opt.step()


@cuda
def test_fused_ema_is_bitwise_the_eager_one():
    from casmi.nn.training import EMA

    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(*s, device="cuda")) for s in [(512, 512), (1000,), (64, 3, 7), (1,)]]
    eager, fused = EMA(params, 0.999), EMA(params, 0.999, fused=True)
    for _ in range(5):
        with torch.no_grad():
            for p in params:
                p.add_(torch.randn_like(p))
        eager.update()
        fused.update()
    worst = max(float((a - b).abs().max()) for a, b in zip(eager.avg, fused.avg, strict=True))
    assert worst == 0 and torch.equal(eager.n, fused.n), worst
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fused.update()
        eager.update()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused.update()
    for _ in range(3):
        g.replay()
        eager.update()
    assert all(torch.equal(a, b) for a, b in zip(eager.avg, fused.avg, strict=True)) and torch.equal(eager.n, fused.n)


@cuda
def test_stacked_optimisers_in_a_captured_train_step_are_bitwise_the_gathering_ones():
    from types import SimpleNamespace

    from casmi.nn.training import EMA, make_optimizers

    cfg = SimpleNamespace(optimizer="normuon", muon_lr=0.02, muon_wd=0.05, lr=1e-3, weight_decay=0.01)

    def build(fast: bool):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(),
                                    torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 8)).cuda()
        hidden = [model[2].weight, model[4].weight]
        opts = make_optimizers(model, hidden, cfg, stacked=fast)
        params = list(model.parameters())
        ema = EMA(params, 0.99, fused=fast)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        x, y = torch.zeros(16, 32, device="cuda"), torch.zeros(16, 8, device="cuda")

        def body():
            loss = (model(x) - y).square().mean()
            for p, g in zip(params, torch.autograd.grad(loss, params), strict=True):
                p.grad.copy_(g)
            for o in opts:
                o.step()
            ema.update()

        return model, opts, ema, x, y, body

    runs = [build(fast) for fast in (False, True)]
    gen = torch.Generator(device="cuda").manual_seed(1)
    batches = [(torch.randn(16, 32, device="cuda", generator=gen), torch.randn(16, 8, device="cuda", generator=gen))
               for _ in range(6)]
    graphs = []
    for *_, x, y, body in runs:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for bx, by in batches[:2]:
                x.copy_(bx), y.copy_(by)
                body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        graphs.append(g)
    for bx, by in batches[2:]:
        for (*_, x, y, _body), g in zip(runs, graphs, strict=True):
            x.copy_(bx), y.copy_(by)
            g.replay()
    (ma, oa, ea, *_), (mb, ob, eb, *_) = runs
    for a, b in zip(ma.parameters(), mb.parameters(), strict=True):
        assert torch.equal(a, b)
    assert all(torch.equal(a, b) for a, b in zip(ea.avg, eb.avg, strict=True))
    for o1, o2 in zip(oa, ob, strict=True):
        for p1, p2 in zip([p for g in o1.param_groups for p in g["params"]],
                          [p for g in o2.param_groups for p in g["params"]], strict=True):
            for k, v in o1.state[p1].items():
                assert torch.equal(v, o2.state[p2][k]), k


@cuda
def test_autotuned_normuon_is_the_exact_one_to_rounding():
    import casmi.nn.optim as O

    torch.manual_seed(0)
    p0, g = torch.randn(8, 64, 128, device="cuda") * 0.02, torch.randn(8, 64, 128, device="cuda") * 1e-3

    def update(autotune: bool, eager: bool = False):
        ps = [torch.nn.Parameter(w.clone()) for w in p0]
        for p, gi in zip(ps, g, strict=True):
            p.grad = gi.clone()
        opt = Muon(ps, lr=0.005, weight_decay=0.05, normuon=True, stacked=True, autotune=autotune)
        if eager:
            opt._normuon_step = O._normuon_update
        opt.step()
        return torch.stack([p.detach() for p in ps]) - p0

    exact, tuned, eager = update(False), update(True), update(False, eager=True)
    scale = (eager - exact).norm() / exact.norm()
    assert (tuned - exact).norm() / exact.norm() < max(1e-3, 3 * scale)


@pytest.mark.parametrize("shape,expected_second_shape", [((48, 96), (1, 1, 1, 96)), ((96, 48), (1, 96, 1))])
def test_normuon_tracks_variance_along_longer_dimension_cpu(shape, expected_second_shape):
    import casmi.nn.optim as O

    torch.manual_seed(0)
    p0, g = torch.randn(*shape), torch.randn(*shape)
    w = torch.nn.Parameter(p0.clone())
    w.grad = g.clone()
    lr, wd, m, b2 = 0.02, 0.25, 0.95, 0.95
    opt = Muon([w], lr=lr, momentum=m, beta2=b2, weight_decay=wd, normuon=True)
    opt._normuon_step = O._normuon_update
    opt.step()
    assert tuple(opt.state[w]["second"].shape) == expected_second_shape
    buf = (1 - m) * g
    v = polar_express(g.lerp(buf, m)).float()
    red_dim = -1 if shape[0] >= shape[1] else -2
    second = (1 - b2) * v.square().mean(red_dim, keepdim=True)
    scaled = v * second.clamp_min(1e-10).rsqrt()
    v = scaled * (v.norm() / scaled.norm().clamp_min(1e-10))
    mask = (v * p0) >= 0
    expected = p0 - lr * max(1.0, shape[0] / shape[1]) ** 0.5 * v - lr * wd * p0 * mask
    torch.testing.assert_close(w.detach(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("stacked", [False, True])
def test_wide_row_blocks_step_as_separate_matrices_cpu(stacked):
    import casmi.nn.optim as O

    torch.manual_seed(0)
    rows, cols = 32, 128
    p0 = [torch.randn(3 * rows, cols) for _ in range(2)]
    grads = [[torch.randn(3 * rows, cols) for _ in range(2)] for _ in range(3)]
    fused = [torch.nn.Parameter(w.clone()) for w in p0]
    parts = [torch.nn.Parameter(w[k * rows : (k + 1) * rows].clone()) for w in p0 for k in range(3)]
    kw = dict(lr=0.02, momentum=0.95, weight_decay=0.1, normuon=True)
    opt, ref = Muon(fused, blocks=3, stacked=stacked, **kw), Muon(parts, **kw)
    opt._normuon_step = O._normuon_update
    ref._normuon_step = O._normuon_update
    for gs in grads:
        for p, g in zip(fused, gs, strict=True):
            if stacked:
                p.grad.copy_(g)
            else:
                p.grad = g.clone()
        for p, g in zip(parts, (g[k * rows : (k + 1) * rows] for g in gs for k in range(3)), strict=True):
            p.grad = g.clone()
        opt.step()
        ref.step()
    assert tuple(opt.state[fused[0]]["second"].shape) == (2, 3, 1, cols)
    assert torch.equal(torch.cat([p.detach() for p in fused]), torch.cat([p.detach() for p in parts]))


@cuda
@pytest.mark.parametrize("stacked", [False, True])
def test_wide_row_blocks_step_as_separate_matrices_cuda(stacked):
    torch.manual_seed(0)
    rows, cols = 32, 128
    p0 = [torch.randn(3 * rows, cols, device="cuda") for _ in range(2)]
    grads = [[torch.randn(3 * rows, cols, device="cuda") for _ in range(2)] for _ in range(3)]
    fused = [torch.nn.Parameter(w.clone()) for w in p0]
    parts = [torch.nn.Parameter(w[k * rows : (k + 1) * rows].clone()) for w in p0 for k in range(3)]
    kw = dict(lr=0.02, momentum=0.95, weight_decay=0.1, normuon=True)
    opt, ref = Muon(fused, blocks=3, stacked=stacked, **kw), Muon(parts, **kw)
    for gs in grads:
        for p, g in zip(fused, gs, strict=True):
            if stacked:
                p.grad.copy_(g)
            else:
                p.grad = g.clone()
        for p, g in zip(parts, (g[k * rows : (k + 1) * rows] for g in gs for k in range(3)), strict=True):
            p.grad = g.clone()
        opt.step()
        ref.step()
    assert tuple(opt.state[fused[0]]["second"].shape) == (2, 3, 1, cols)
    assert torch.equal(torch.cat([p.detach() for p in fused]), torch.cat([p.detach() for p in parts]))


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e3])
@pytest.mark.parametrize("shape", [(48, 96), (96, 48)])
def test_polar_express_handles_extreme_gradient_scales(scale, shape):
    torch.manual_seed(0)
    g = torch.randn(*shape) * scale
    out = polar_express(g).float()
    assert torch.isfinite(out).all()
    s = torch.linalg.svdvals(out)
    assert ((s > 0.7) & (s < 1.25)).float().mean() > 0.95 and s.max() < 1.25


def test_polar_express_zero_gradient_is_zero():
    from casmi.nn.optim import newton_schulz

    g = torch.zeros(32, 64)
    for fn in (polar_express, newton_schulz):
        out = fn(g)
        assert torch.isfinite(out).all() and (out == 0).all()


def test_normuon_rejects_mismatched_legacy_second_shape():
    import casmi.nn.optim as O

    w = torch.nn.Parameter(torch.randn(16, 64))
    w.grad = torch.randn_like(w)
    opt = Muon([w], lr=0.02, normuon=True)
    opt._normuon_step = O._normuon_update
    opt.state[w] = {"momentum_buffer": torch.zeros(1, 16, 64), "second": torch.zeros(1, 16, 1)}
    with pytest.raises(RuntimeError, match="NorMuon state\\['second'\\]"):
        opt.step()



