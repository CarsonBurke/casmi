import time

import numpy as np
import pytest
import torch
import triton

from casmi.models.kernels.frag_pool import fragment_pool as packed_pool
from casmi.models.kernels.frag_pool import fragment_pool_reference as packed_reference

pytestmark = pytest.mark.gpu


def fragment_pool(*args, **kwargs):
    out = packed_pool(*args, **kwargs)
    return out.split(out.shape[-1] // 3, -1)


def reference(*args, **kwargs):
    out = packed_reference(*args, **kwargs)
    return out.split(out.shape[-1] // 3, -1)


def make_case(length=160, d=32, p=4, slots_per_chunk=19):
    rng = np.random.default_rng(53)
    rows, chunks = 4, 7
    chunk_row = np.array([2, 0, 1, 0, 2, 0, 0], dtype=np.int64)
    atoms = np.array([128, 8, 20, 0, 12], dtype=np.int64)
    owner = np.zeros((rows, length), np.int64)
    atom = np.zeros((rows, length), bool)
    placements = [(0, 0, 0), (0, 130, 1), (1, 5, 2), (2, 0, 3), (2, 20, 4)]
    byrow = {}
    for row, start, m in placements:
        owner[row, start : start + atoms[m] + 1] = m
        atom[row, start + 1 : start + atoms[m] + 1] = True
        byrow.setdefault(row, []).append((start + 1, m))
    slots = chunks * slots_per_chunk
    lo, hi = np.zeros(slots, np.uint64), np.zeros(slots, np.uint64)
    base, fm = np.zeros(slots, np.int64), np.zeros(slots, np.int64)
    for chunk, row in enumerate(chunk_row):
        for j in range(slots_per_chunk - 2):
            slot = chunk * slots_per_chunk + j
            b, m = byrow[row][j % len(byrow[row])]
            base[slot], fm[slot] = b, m
            n = atoms[m]
            keep = rng.random(n) < (j % 5 + 1) / 5
            if j == 0:
                keep[:] = True
            mask = sum(1 << int(k) for k in np.flatnonzero(keep))
            lo[slot], hi[slot] = np.uint64(mask & ((1 << 64) - 1)), np.uint64(mask >> 64)
    base[-1], fm[-1], lo[-1], hi[-1] = length - 1, 0, np.uint64(2**64 - 1), np.uint64(2**64 - 1)
    device = "cuda"
    torch.manual_seed(761)
    h = torch.randn(rows, length, d, device=device) * torch.tensor(atom, device=device)[..., None]
    w = torch.exp(torch.randn(rows, length, p, device=device).clamp(-8, 8))
    w *= torch.tensor(atom, device=device)[..., None]
    v = (w[..., None] * torch.randn(rows, length, p, d // p, device=device)).reshape(rows, length, d)
    metadata = [torch.tensor(a.copy(), device=device) for a in
                (lo.view(np.int64), hi.view(np.int64), base, chunk_row, fm, owner, atoms)]
    return [h.requires_grad_(), w.requires_grad_(), v.requires_grad_(), *metadata]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("d,p", [(32, 4), (256, 4)])
def test_values_gradients_and_determinism(dtype, d, p):
    args = make_case(d=d, p=p)
    target_args = [x.detach().clone().requires_grad_(i < 3) for i, x in enumerate(args)]
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        actual = fragment_pool(*args, output_dtype=dtype)
        expected = reference(*target_args, output_dtype=dtype)
    for a, e in zip(actual, expected, strict=True):
        assert a.dtype == dtype
        rtol = {torch.float32: 2e-5, torch.bfloat16: 0.008, torch.float16: 1e-3}[dtype]
        torch.testing.assert_close(a, e, rtol=rtol, atol=3e-5)
    packed_grad = torch.randn((actual[0].shape[0], 3, d), device="cuda", dtype=dtype) * 0.1
    gradients = list(packed_grad.unbind(1))
    grads = torch.autograd.grad(actual, args[:3], gradients)
    ref_grads = torch.autograd.grad(expected, target_args[:3], gradients)
    for a, e in zip(grads, ref_grads, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, e, rtol=8e-5, atol=4e-5)
    again = fragment_pool(*args, output_dtype=dtype)
    again_grads = torch.autograd.grad(again, args[:3], gradients)
    for a, b in zip(grads, again_grads, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compile_and_capture(dtype):
    args = make_case(d=256, slots_per_chunk=17)
    fn = torch.compile(lambda *a: fragment_pool(*a, output_dtype=dtype),
                       fullgraph=True, dynamic=False)
    grad = [torch.randn((args[3].numel(), args[0].shape[-1]), device="cuda", dtype=dtype) * 0.1
            for _ in range(3)]

    def run():
        out = fn(*args)
        return out, torch.autograd.grad(out, args[:3], grad)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected, expected_g = run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual, actual_g = run()
    graph.replay()
    torch.cuda.synchronize()
    for a, e in zip((*actual, *actual_g), (*expected, *expected_g), strict=True):
        assert torch.equal(a, e)
    with torch.no_grad():
        for i in (3, 4, 5, 6, 7, 8):
            args[i].copy_(args[i].roll(1, 0))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected, expected_g = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    for a, e in zip((*actual, *actual_g), (*expected, *expected_g), strict=True):
        assert torch.equal(a, e)


def test_clamped_denominator_and_zero_atoms():
    args = make_case(slots_per_chunk=3)
    with torch.no_grad():
        args[1][..., 0] = torch.finfo(torch.float32).tiny / 4
        args[2][..., :8] = 0
    ref_args = [x.detach().clone().requires_grad_(i < 3) for i, x in enumerate(args)]
    actual, expected = fragment_pool(*args), reference(*ref_args)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=2e-5, rtol=2e-5)
    g = [torch.randn_like(a) * 0.01 for a in actual]
    g[1][..., :8] *= torch.finfo(torch.float32).tiny
    ag = torch.autograd.grad(actual, args[:3], g)
    eg = torch.autograd.grad(expected, ref_args[:3], g)
    for a, e in zip(ag, eg, strict=True):
        torch.testing.assert_close(a, e, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("scale", [0.25, 1.0])
def test_nonzero_numerator_at_denominator_clamp(scale):
    tiny = torch.finfo(torch.float32).tiny
    h = torch.zeros((1, 32, 16), device="cuda", requires_grad=True)
    w, v = torch.zeros((1, 32, 1), device="cuda"), torch.zeros_like(h)
    w[0, 0, 0], v[0, 0, 0] = tiny * scale, tiny / 4
    w.requires_grad_()
    v.requires_grad_()
    vec = lambda x: torch.tensor(x, device="cuda", dtype=torch.int64)  # noqa: E731
    args = [h, w, v, vec([1, 0, 0]), vec([0, 0, 0]), vec([0, 0, 0]), vec([0]),
            vec([0, 0, 0]), vec([0] * 32), vec([1])]
    out = fragment_pool(*args)
    torch.testing.assert_close(out[1][0, 0], torch.tensor(0.25, device="cuda"), rtol=0, atol=0)
    grad = torch.zeros_like(out[1])
    grad[0, 0] = tiny
    dw, dv = torch.autograd.grad(out[1], (w, v), grad)
    torch.testing.assert_close(dv[0, 0, 0], torch.tensor(1.0, device="cuda"), rtol=0, atol=1e-6)
    torch.testing.assert_close(dw[0, 0, 0], torch.tensor(-0.25 if scale == 1 else 0., device="cuda"),
                               rtol=0, atol=1e-6)


def test_single_atom_is_exact_fp32():
    torch.manual_seed(193)
    h = torch.randn((1, 32, 64), device="cuda")
    v = torch.randn_like(h)
    w = torch.ones((1, 32, 1), device="cuda")
    lo = torch.bitwise_left_shift(torch.ones(32, device="cuda", dtype=torch.int64),
                                  torch.arange(32, device="cuda"))
    zero = torch.zeros(32, device="cuda", dtype=torch.int64)
    out = fragment_pool(h, w, v, lo, zero, zero, zero[:1], zero, zero, zero[:1] + 32)
    assert torch.equal(out[0], h[0])
    assert torch.equal(out[1], v[0])


def test_pool_projection_parameter_gradients():
    args = make_case(slots_per_chunk=9)
    h, d, p = args[0], args[0].shape[-1], args[1].shape[-1]
    q = torch.randn(d, p, device="cuda", requires_grad=True) * 0.2
    v = torch.randn(d, d, device="cuda", requires_grad=True) * 0.2
    mask = h.detach().abs().sum(-1) != 0
    with torch.autocast("cuda", enabled=False):
        w = torch.exp(10 * torch.tanh(h @ q / 10)) * mask[..., None]
        wv = (w[..., None] * (h @ v).view(*h.shape[:2], p, d // p)).reshape_as(h)
        actual = fragment_pool(h, w, wv, *args[3:])
        expected = reference(h, w, wv, *args[3:])
    grad = [torch.randn_like(a) * 0.1 for a in actual]
    ag = torch.autograd.grad(actual, (h, q, v), grad, retain_graph=True)
    eg = torch.autograd.grad(expected, (h, q, v), grad)
    for a, e in zip(ag, eg, strict=True):
        torch.testing.assert_close(a, e, atol=5e-5, rtol=1e-4)


def test_large_fragment_complement_against_float64():
    args = make_case()
    with torch.no_grad():
        atom = args[0].abs().sum(-1) != 0
        args[0].copy_((1 + args[0] * 0.01) * atom[..., None])
        args[3][0], args[4][0], args[5][0], args[7][0] = -1, 2**63 - 1, 1, 0
        actual = fragment_pool(*args)
        exact = reference(*[x.double() if i < 3 else x for i, x in enumerate(args)], output_dtype=torch.float64)
    torch.testing.assert_close(actual[2][0], exact[2][0].float(), rtol=0, atol=8e-5)


def test_dynamic_shapes_zero_recompilation():
    configs = [(144, 16), (153, 19), (176, 32), (185, 37), (224, 43)]
    cases = []
    for length, spc in configs:
        args = make_case(length=length, d=256, p=4, slots_per_chunk=spc)
        ref_args = [x.detach().clone().requires_grad_(i < 3) for i, x in enumerate(args)]
        packed_grad = torch.randn((args[3].numel(), 3, 256), device="cuda", dtype=torch.float32) * 0.1
        cases.append((args, ref_args, list(packed_grad.unbind(1))))
    elapsed_ms = 0.0
    compiles = []
    prev_listener = triton.knobs.compilation.listener
    try:
        for i, (args, ref_args, gradients) in enumerate(cases):
            if i > 0:
                triton.knobs.compilation.listener = lambda **kw: compiles.append(kw["metadata"].get("name", ""))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            actual = fragment_pool(*args, output_dtype=torch.float32)
            grads = torch.autograd.grad(actual, args[:3], gradients)
            if i > 0:
                torch.cuda.synchronize()
                elapsed_ms += (time.perf_counter() - t0) * 1000.0
                triton.knobs.compilation.listener = prev_listener
            expected = reference(*ref_args, output_dtype=torch.float32)
            ref_grads = torch.autograd.grad(expected, ref_args[:3], gradients)
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=2e-5, atol=3e-5)
            for a, e in zip(grads, ref_grads, strict=True):
                torch.testing.assert_close(a, e, rtol=8e-5, atol=4e-5)
    finally:
        triton.knobs.compilation.listener = prev_listener
    assert not compiles, f"unexpected Triton compilations on shapes 2..5: {compiles}"
    assert elapsed_ms < 50.0, f"dynamic shapes 2..5 took {elapsed_ms:.1f} ms"
