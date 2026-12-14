import math
import time

import pytest
import torch
import triton
from torch import nn

from casmi.models.forward.likelihood import scatter_lse
from casmi.models.forward.model import LOGIT_CAP
from casmi.models.kernels.pair_lse import pair_lse, pair_lse_reference


def _case(device="cpu", dtype=torch.float32, items=30, width=128, dummy=131073):
    g = torch.Generator().manual_seed(872)
    counts = torch.randint(0, 7, (211,), generator=g)
    counts[0], counts[1], counts[2], counts[100], counts[-1] = 0, 1, 511, 4097, dummy
    rows = torch.repeat_interleave(torch.arange(len(counts)), counts)
    spec = torch.arange(len(counts)) // 23
    frag = torch.randint(0, 550, (len(rows),), generator=g)
    film = torch.randn(int(spec[-1]) + 1, 2 * width, generator=g) * 0.2
    gamma, beta = film.chunk(2, -1)
    floats = [torch.randn(550, width, generator=g).to(dtype), gamma, beta,
              torch.randn(width, width, generator=g) / width**0.5,
              torch.randn(width, generator=g) * 0.1,
              torch.randn(width, generator=g) * 0.1 + 1,
              torch.randn(width, generator=g) * 0.1,
              torch.randn(items, width, generator=g) / width**0.5,
              torch.randn(items, generator=g) * 0.1]
    floats = [x.to(device) for x in floats]
    floats[1], floats[2] = film.to(device).chunk(2, -1)
    return (*floats, frag.to(device), rows.to(device), spec.to(device))


@pytest.mark.parametrize("width", [32, 128])
@pytest.mark.parametrize("autocast", [False, True])
def test_cpu_dispatch_is_bitwise_original_modules(width, autocast, monkeypatch):
    def forbidden():
        raise AssertionError("CPU dispatch initialized CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    args = _case(width=width, dummy=127)
    hidden = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
    out = nn.Linear(width, 30)
    with torch.no_grad():
        for target, source in zip((*hidden[1].parameters(), *hidden[2].parameters(), *out.parameters()), args[3:9], strict=True):
            target.copy_(source)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            p, g, b, *_, pf, pr, rs = args
            h = p[pf] * (1 + g[rs[pr]].tanh()) + b[rs[pr]]
            h = hidden(h)
            with torch.autocast("cpu", enabled=False):
                raw = out(h.float())
                ref = scatter_lse(LOGIT_CAP * (raw / LOGIT_CAP).tanh(), pr, len(rs))
            actual, maximum = pair_lse(*args)
            assert torch.equal(actual, ref)
            assert torch.equal(maximum, raw.abs().amax())
            assert all(torch.equal(a, b) for a, b in zip(pair_lse_reference(*args), (actual, maximum), strict=True))


def test_forward_only_checks_every_float_and_allows_no_grad():
    args = _case(width=32, dummy=0)
    for i in range(9):
        changed = list(args)
        changed[i] = changed[i].clone().requires_grad_()
        with pytest.raises(RuntimeError, match="forward-only"):
            pair_lse(*changed)
        with torch.no_grad():
            pair_lse(*changed)


def test_cpu_empty_pairs_and_compiled_dispatch():
    args = list(_case(width=32, dummy=0))
    args[9], args[10] = args[9][:0], args[10][:0]
    with torch.no_grad():
        out, maximum = pair_lse(*args)
        assert out.isneginf().all() and maximum == 0
        compiled = torch.compile(pair_lse, dynamic=False, fullgraph=True, backend="aot_eager")
        actual = compiled(*args)
        assert all(torch.equal(x, y) for x, y in zip(actual, (out, maximum), strict=True))


def _autocast(bf16):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16)


def _assert_close(actual, ref, args, bf16):
    y, maximum = actual
    target, target_max = ref
    assert y.dtype == torch.float32
    assert torch.equal(y.isneginf(), target.isneginf())
    finite = target.isfinite()
    n = torch.bincount(args[10], minlength=len(args[11])).float()
    u = 2.0**-24
    gamma = n * u / (1 - n * u)
    lse_bound = -torch.log1p(-(gamma + 32 * u))
    mlp = 6e-3 if bf16 else 3e-5
    delta = (y - target).abs()
    assert (delta[finite] <= (mlp + lse_bound[:, None]).expand_as(y)[finite]).all(), float(delta[finite].max())
    torch.testing.assert_close(maximum, target_max, rtol=2e-3 if bf16 else 1e-5, atol=mlp)


GPU = pytest.mark.gpu


@pytest.mark.gpu
@GPU
@pytest.mark.parametrize("bf16", [False, True])
def test_cuda_dtype_boundaries(bf16):
    args = _case("cuda", torch.bfloat16 if bf16 else torch.float32, dummy=0)
    p, g, b, w, bias, nw, nb, ow, ob, pf, pr, rs = args
    with torch.no_grad(), _autocast(bf16):
        h = p[pf] * (1 + g[rs[pr]].tanh()) + b[rs[pr]]
        assert h.dtype == torch.float32
        h = torch.nn.functional.gelu(h)
        assert h.dtype == torch.float32
        h = torch.nn.functional.linear(h, w, bias)
        assert h.dtype == (torch.bfloat16 if bf16 else torch.float32)
        h = torch.nn.functional.layer_norm(h, (128,), nw, nb)
        assert h.dtype == torch.float32
        h = torch.nn.functional.gelu(h)
        assert h.dtype == torch.float32
        with torch.autocast("cuda", enabled=False):
            assert torch.nn.functional.linear(h.float(), ow, ob).dtype == torch.float32


@pytest.mark.gpu
@GPU
def test_cuda_float32_autocast_is_the_fp32_path():
    args = _case("cuda", torch.float32, 30)
    with torch.no_grad():
        plain = pair_lse(*args)
        with torch.autocast("cuda", dtype=torch.float32):
            under = pair_lse(*args)
    assert all(torch.equal(a, b) for a, b in zip(under, plain, strict=True))


@pytest.mark.gpu
@GPU
def test_cuda_bf16_autocast_takes_an_fp32_projection():
    args = _case("cuda", torch.float32, 30)
    with torch.no_grad(), _autocast(True):
        _assert_close(pair_lse(*args), pair_lse_reference(*args), args, True)


@pytest.mark.gpu
@GPU
@pytest.mark.parametrize("width", [8, 48])
def test_cuda_rejects_widths_the_tiles_cannot_cover(width):
    with torch.no_grad(), pytest.raises(ValueError, match="power of two"):
        pair_lse(*_case("cuda", torch.float32, 30, width, dummy=0))


@pytest.mark.gpu
@GPU
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize(("items", "width"), [(1, 128), (30, 128), (37, 128), (64, 128), (42, 16), (42, 32), (42, 64)])
def test_cuda_sorted_head_is_deterministic_compiled_and_captured(bf16, items, width):
    args = _case("cuda", torch.bfloat16 if bf16 else torch.float32, items, width)
    original = [x.clone() for x in args]
    with torch.no_grad(), _autocast(bf16):
        ref = pair_lse_reference(*args)
        out = pair_lse(*args)
        _assert_close(out, ref, args, bf16)
        assert all(torch.equal(a, b) for a, b in zip(out, pair_lse(*args), strict=True))
        fn = torch.compile(pair_lse, dynamic=False, fullgraph=True)
        compiled = fn(*args)
        assert all(torch.equal(a, b) for a, b in zip(compiled, out, strict=True))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = fn(*args)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(captured, out, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(args, original, strict=True))


@pytest.mark.gpu
@GPU
@pytest.mark.parametrize("pairs", [0, 1, 31, 32, 33, 127, 128, 129, 16401])
def test_cuda_single_row_padding_and_unshifted_exp_bound(pairs):
    args = list(_case("cuda", items=3, dummy=0))
    args[9] = torch.zeros(pairs, device="cuda", dtype=torch.int32)
    args[10] = torch.full((pairs,), len(args[11]) - 1, device="cuda", dtype=torch.int32)
    args[7].zero_()
    args[8].copy_(torch.tensor([-30000.0, 0.0, 30000.0], device="cuda"))
    with torch.no_grad():
        out, maximum = pair_lse(*args)
        ref, _ = pair_lse_reference(*args)
    assert out[:-1].isneginf().all()
    if not pairs:
        assert out.isneginf().all() and maximum == 0
    else:
        exact = torch.tensor([-30.0, 0.0, 30.0], device="cuda", dtype=torch.float64) + math.log(pairs)
        depth = 28
        u = 2.0**-24
        bound = depth * u / (1 - depth * u) + 8 * u * exact.abs().max()
        assert ((out[-1].double() - exact).abs() <= bound).all()
        reference_bound = pairs * u / (1 - pairs * u) + float(bound)
        assert ((out[-1] - ref[-1]).abs() <= reference_bound).all()


@pytest.mark.gpu
@GPU
def test_tf32x3_dots_are_at_fp32_rounding_scale():
    import triton
    import triton.language as tl

    @triton.jit
    def dot(a, w, out, COLS: tl.constexpr, BC: tl.constexpr):
        row = tl.program_id(0) * 32 + tl.arange(0, 32)
        k = tl.arange(0, 32)
        col = tl.arange(0, BC)
        acc = tl.full((32, BC), 0.0, tl.float32)
        for step in range(4):
            kk = step * 32 + k
            av = tl.load(a + row[:, None] * 128 + kk[None, :])
            wv = tl.load(w + col[None, :] * 128 + kk[:, None], col[None, :] < COLS, 0)
            acc = tl.dot(av, wv, acc, input_precision="tf32x3")
        tl.store(out + row[:, None] * COLS + col[None, :], acc, col[None, :] < COLS)

    g = torch.Generator().manual_seed(435)
    for cols in (30, 42, 128):
        a = torch.randn(1024, 128, generator=g)
        w = torch.randn(cols, 128, generator=g) / 128**0.5
        oracle = a.double() @ w.double().T
        scale = a.double().abs() @ w.double().abs().T
        a, w = a.cuda(), w.cuda()
        out = torch.empty(1024, cols, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            assert not torch.backends.cuda.matmul.allow_tf32
            ieee = a @ w.T
            dot[(32,)](a, w, out, cols, triton.next_power_of_2(cols), num_warps=4, num_stages=1)
        u = 2.0**-24
        bound = 128 * u / (1 - 128 * u) * scale
        for label, result in (("ieee", ieee), ("tf32x3", out)):
            error = result.cpu().double() - oracle
            relative_l2 = error.norm() / oracle.norm()
            print(f"{label} cols={cols}: relative L2={float(relative_l2):.3g}, max abs={float(error.abs().max()):.3g}")
            assert (error.abs() <= bound).all()
            assert relative_l2 < 5e-7


@pytest.mark.gpu
@GPU
def test_dynamic_shapes_zero_recompilation():
    configs = [(73, 4201), (112, 5113), (157, 6311), (192, 7703), (263, 9109)]
    cases = []
    for n_rows, dummy in configs:
        g = torch.Generator().manual_seed(872 + n_rows)
        counts = torch.randint(0, 7, (n_rows,), generator=g)
        counts[0], counts[1], counts[-1] = 0, 1, dummy
        rows = torch.repeat_interleave(torch.arange(n_rows), counts)
        spec = torch.arange(n_rows) // 19
        frag = torch.randint(0, 550, (len(rows),), generator=g)
        width, items = 128, 42
        film = torch.randn(int(spec[-1]) + 1, 2 * width, generator=g) * 0.2
        gamma, beta = film.chunk(2, -1)
        floats = [torch.randn(550, width, generator=g), gamma, beta,
                  torch.randn(width, width, generator=g) / width**0.5,
                  torch.randn(width, generator=g) * 0.1,
                  torch.randn(width, generator=g) * 0.1 + 1,
                  torch.randn(width, generator=g) * 0.1,
                  torch.randn(items, width, generator=g) / width**0.5,
                  torch.randn(items, generator=g) * 0.1]
        floats = [x.cuda() for x in floats]
        floats[1], floats[2] = film.cuda().chunk(2, -1)
        cases.append((*floats, frag.cuda(), rows.cuda(), spec.cuda()))
    elapsed_ms = 0.0
    compiles = []
    prev_listener = triton.knobs.compilation.listener
    try:
        with torch.no_grad():
            for i, args in enumerate(cases):
                if i > 0:
                    triton.knobs.compilation.listener = lambda **kw: compiles.append(kw["metadata"].get("name", ""))
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                out = pair_lse(*args)
                if i > 0:
                    torch.cuda.synchronize()
                    elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    triton.knobs.compilation.listener = prev_listener
                ref = pair_lse_reference(*args)
                _assert_close(out, ref, args, False)
    finally:
        triton.knobs.compilation.listener = prev_listener
    assert not compiles, f"unexpected Triton compilations on shapes 2..5: {compiles}"
    assert elapsed_ms < 50.0, f"dynamic shapes 2..5 took {elapsed_ms:.1f} ms"

