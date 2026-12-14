import time

import pytest
import torch
import torch.nn.functional as F
import triton

from casmi.models.kernels.frag_mlp import _activation, _table_sum, fragment_mlp
from casmi.models.kernels.gather import gather

pytestmark = pytest.mark.gpu


def case(d=256, dp=128, dtype=torch.float32, slots=79):
    torch.manual_seed(524)
    specs = [(slots, 3*d), (2*d, 7*d), (2*d,), (37, 2*d), (29, 2*d),
             (9, 2*d), (4, 2*d), (d, 2*d), (d,), (d,), (d,), (dp, d), (dp,)]
    args = []
    for i, shape in enumerate(specs):
        x = torch.randn(shape, device="cuda", dtype=dtype if i in (0, 4) else torch.float32)
        if i in (1, 7, 11):
            x *= shape[-1] ** -.5
        elif i in (2, 3, 4, 5, 6, 8, 10, 12):
            x *= .1
        elif i == 9:
            x = 1 + x * .1
        args.append(x.requires_grad_())
    directed = torch.randint(0, 24, (slots, 3), device="cuda")
    directed[::2, 1:] = 36
    idx = [directed, torch.randint(1, 20, (slots,), device="cuda"),
           torch.randint(1, 6, (slots,), device="cuda"), torch.arange(slots, device="cuda") % 4]
    for i, x in enumerate(idx):
        x[-slots//3:] = 36 if i == 0 else 0
    with torch.no_grad():
        args[3][36] = 0
    return args, idx


def reference(*a, exact=False):
    pooled, w1, b1, cut, form, mol, cuts, w2, b2, nw, nb, wp, bp, directed, fi, mi, ni = a
    d = w2.shape[0]
    lookup = (lambda x, i: x[i].sum(1) if i.ndim == 2 else x[i]) if exact else gather
    h = F.linear(pooled, w1[:, :3*d], b1)
    if not exact:
        h = h.float()
    h = h + lookup(cut, directed) + lookup(form, fi) + lookup(mol, mi) + lookup(cuts, ni)
    hidden = F.gelu(h.to(pooled.dtype))
    return F.linear(F.layer_norm(F.linear(hidden, w2, b2), (d,), nw, nb), wp, bp)


def custom(*a):
    return F.linear(fragment_mlp(*a[:11], *a[13:]), a[11], a[12])


def assert_error(actual, expected, relative, absolute=1e-5):
    a, e = actual.double(), expected.double()
    diff = a - e
    rel = (diff.norm() / e.norm().clamp_min(1e-20)).item()
    maxerr = diff.abs().max().item()
    assert rel <= relative or maxerr <= absolute, (rel, maxerr)
    assert maxerr <= absolute + 8 * relative * e.square().mean().sqrt().item(), (rel, maxerr)
    return rel, maxerr


@pytest.mark.parametrize("d,dp", [(256, 128), (384, 256), (512, 128), (512, 256)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_values_every_gradient_and_determinism(d, dp, dtype):
    args, idx = case(d, dp, dtype)
    ref_args = [a.detach().clone().requires_grad_() for a in args]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        out, ref = custom(*args, *idx), reference(*ref_args, *idx)
    grad = torch.randn_like(out) * .1
    actual_g = torch.autograd.grad(out, args, grad)
    reference_g = torch.autograd.grad(ref, ref_args, grad)
    tolerance = 5e-5 if dtype == torch.float32 else .015
    errors = [assert_error(a, e, tolerance) for a, e in zip((out, *actual_g), (ref, *reference_g), strict=True)]
    assert actual_g[1][:, 3*d:].count_nonzero() == 0
    assert actual_g[3][24:36].count_nonzero() == 0
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        again = custom(*args, *idx)
    again_g = torch.autograd.grad(again, args, grad)
    for a, e in zip((out, *actual_g), (again, *again_g), strict=True):
        assert torch.equal(a, e)
    print(f"current d={d} dp={dp} {dtype}: {errors}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp64_oracle(dtype):
    args, idx = case(dtype=dtype, slots=79)
    exact_args = [a.detach().cpu().double().requires_grad_() for a in args]
    exact_idx = [a.cpu() for a in idx]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        out = custom(*args, *idx)
        current = reference(*args, *idx)
    grad = torch.randn_like(out) * .1
    actual_g = torch.autograd.grad(out, args, grad)
    current_g = torch.autograd.grad(current, args, grad)
    torch.set_num_threads(4)
    oracle = reference(*exact_args, *exact_idx, exact=True)
    exact_g = torch.autograd.grad(oracle, exact_args, grad.cpu().double())
    tolerance = 8e-5 if dtype == torch.float32 else .03
    errors, current_errors = [], []
    for a, c, e in zip((out, *actual_g), (current, *current_g), (oracle, *exact_g), strict=True):
        errors.append(assert_error(a.cpu(), e, tolerance))
        current_errors.append(assert_error(c.cpu(), e, tolerance))
    print(f"oracle {dtype}: custom {errors}; current {current_errors}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fullgraph_and_capture_changing_indices(dtype):
    args, idx = case(dtype=dtype, slots=67)
    compiled = torch.compile(custom, dynamic=False, fullgraph=True)
    compiled_ref = torch.compile(reference, dynamic=False, fullgraph=True)
    grad = torch.randn((67, 128), device="cuda", dtype=dtype) * .1

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            out = compiled(*args, *idx)
        return (out, *torch.autograd.grad(out, args, grad))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected = run()
    torch.cuda.synchronize()
    ref_args = [a.detach().clone().requires_grad_() for a in args]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        ref = compiled_ref(*ref_args, *idx)
    ref_g = torch.autograd.grad(ref, ref_args, grad)
    tolerance = 5e-5 if dtype == torch.float32 else .015
    for a, e in zip(expected, (ref, *ref_g), strict=True):
        assert_error(a, e, tolerance)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = run()
    graph.replay()
    torch.cuda.synchronize()
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a, e)
    for i in idx:
        i.copy_(i.roll(7, 0))
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.current_stream())
        expected = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a, e)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_uniform_blocks_and_skew_against_fp64(dtype):
    torch.manual_seed(911)
    grad = torch.randn((4097, 64), device="cuda", dtype=dtype) * .01
    idx = torch.randint(0, 9, (4097, 3), device="cuda")
    idx[:3500] = 12
    actual = _table_sum(grad, idx, 16, torch.float32)
    cpu_grad = grad.cpu().double().repeat_interleave(3, 0)
    exact = torch.zeros((16, 64), dtype=torch.float64).index_add_(0, idx.cpu().flatten(), cpu_grad)
    assert_error(actual.cpu(), exact, 1e-6, 2e-6)
    assert torch.equal(actual, _table_sum(grad, idx, 16, torch.float32))


def test_rejects_unsupported_metadata():
    args, idx = case()
    with pytest.raises(ValueError, match="FP32"):
        fragment_mlp(*args[:3], args[3].bfloat16(), *args[4:11], *idx)
    with pytest.raises(ValueError, match="contiguous"):
        fragment_mlp(*args[:11], idx[0].T.contiguous().T, *idx[1:])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp32_sum_order_before_activation_rounding(dtype):
    args, idx = case(dtype=dtype, slots=7)
    h = torch.full((7, 512), 2., device="cuda", dtype=dtype, requires_grad=True)
    cut, form, mol, counts = args[3:7]
    with torch.no_grad():
        cut[0], cut[1], cut[2] = 1e8, -1e8, 3.
        form[:] = .5
        mol[:] = -.25
        counts[:] = .125
        idx[0][:] = torch.tensor([0, 1, 2], device="cuda")
    out, _ = _activation(h, cut, form, mol, counts, *idx, True)
    exact = F.gelu(torch.full_like(h, 5.375))
    torch.testing.assert_close(out, exact, rtol=2e-6, atol=1e-6)
    grad = torch.randn_like(out) * .01
    actual_g = torch.autograd.grad(out, (h, cut, form, mol, counts), grad)
    ref = F.gelu((h.float() + gather(cut, idx[0]) + gather(form, idx[1]).float()
                  + gather(mol, idx[2]) + gather(counts, idx[3])).to(dtype))
    ref_g = torch.autograd.grad(ref, (h, cut, form, mol, counts), grad)
    for a, e in zip(actual_g, ref_g, strict=True):
        assert_error(a, e, 2e-5)


def test_zero_second_linear():
    args, idx = case(dtype=torch.bfloat16)
    with torch.no_grad():
        args[7].zero_()
        args[8].zero_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, ref = custom(*args, *idx), reference(*args, *idx)
    grad = torch.randn_like(out) * .01
    ag = torch.autograd.grad(out, args, grad)
    eg = torch.autograd.grad(ref, args, grad)
    for a, e in zip((out, *ag), (ref, *eg), strict=True):
        assert_error(a, e, .015)


@pytest.mark.parametrize("fuse_first", [False, True])
def test_strided_weight_and_bias(fuse_first):
    args, idx = case(dtype=torch.bfloat16)
    if fuse_first:
        idx = [i.int() for i in idx]
    args[1] = args[1].detach().T.contiguous().T.bfloat16().requires_grad_()
    args[2] = args[2].detach().bfloat16().repeat_interleave(2)[::2].requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = F.linear(fragment_mlp(*args[:11], *idx, fuse_first=fuse_first), args[11], args[12])
        ref = reference(*args, *idx)
    grad = torch.randn_like(out) * .01
    ag = torch.autograd.grad(out, args, grad)
    eg = torch.autograd.grad(ref, args, grad)
    for a, e in zip((out, *ag), (ref, *eg), strict=True):
        assert_error(a, e, .015)


def test_shared_first_parameter_and_table_builders():
    args, idx = case(dtype=torch.bfloat16)
    d = args[7].shape[0]
    sources = [torch.randn((rows, d), device="cuda", requires_grad=True) * .1 for rows in (37, 29, 9, 4)]
    params = [a for i, a in enumerate(args) if i not in (3, 4, 5, 6)] + sources

    def build(fn):
        cut, form, mol, counts = sources
        w = args[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            per_form = F.linear(form, w[:, 4*d:5*d])
            with torch.autocast("cuda", enabled=False):
                per_cut = F.linear(cut, w[:, 3*d:4*d])
                per_mol = F.linear(mol, w[:, 6*d:])
                cuts_table = F.linear(counts, w[:, 5*d:6*d])
            return fn(*args[:3], per_cut, per_form, per_mol, cuts_table, *args[7:], *idx)

    out, ref = build(custom), build(reference)
    grad = torch.randn_like(out) * .01
    ag = torch.autograd.grad(out, params, grad)
    eg = torch.autograd.grad(ref, params, grad)
    for a, e in zip((out, *ag), (ref, *eg), strict=True):
        assert_error(a, e, .015)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dynamic_shapes_zero_recompilation(dtype):
    shapes = (64, 89, 128, 211, 317)
    cases = []
    for slots in shapes:
        args, idx = case(d=256, dp=128, dtype=dtype, slots=slots)
        ref_args = [a.detach().clone().requires_grad_() for a in args]
        grad = torch.randn((slots, 128), device="cuda", dtype=dtype) * .1
        cases.append((args, ref_args, idx, grad))
    tolerance = 5e-5 if dtype == torch.float32 else .015
    elapsed_ms = 0.0
    compiles = []
    prev_listener = triton.knobs.compilation.listener
    try:
        for i, (args, ref_args, idx, grad) in enumerate(cases):
            if i > 0:
                triton.knobs.compilation.listener = lambda **kw: compiles.append(kw["metadata"].get("name", ""))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                out = custom(*args, *idx)
            actual_g = torch.autograd.grad(out, args, grad)
            if i > 0:
                torch.cuda.synchronize()
                elapsed_ms += (time.perf_counter() - t0) * 1000.0
                triton.knobs.compilation.listener = prev_listener
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                ref = reference(*ref_args, *idx)
            ref_g = torch.autograd.grad(ref, ref_args, grad)
            for a, e in zip((out, *actual_g), (ref, *ref_g), strict=True):
                assert_error(a, e, tolerance)
    finally:
        triton.knobs.compilation.listener = prev_listener
    assert not compiles, f"unexpected Triton compilations on shapes 2..5 ({dtype}): {compiles}"
    assert elapsed_ms < 50.0, f"dynamic shapes 2..5 ({dtype}) took {elapsed_ms:.1f} ms"
