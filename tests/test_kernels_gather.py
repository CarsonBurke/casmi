import pytest
import torch

from casmi.kernels.gather import gather, segment_sum


def _case(device, dtype, m=5000, rows=300, f=200, seed=0):
    """Indices with the shapes the model gathers with: a few rows with hundreds of entries (a molecule's slots),
    many with a few, some with none."""
    g = torch.Generator().manual_seed(seed)
    heavy = torch.randint(0, 8, (m // 2,), generator=g)
    light = torch.randint(0, rows - 20, (m - m // 2,), generator=g)  # the last 20 rows get nothing
    idx = torch.cat([heavy, light])[torch.randperm(m, generator=g)]
    x = torch.randn(rows, f, generator=g).to(dtype)
    grad = torch.randn(m, f, generator=g).to(dtype)
    return x.to(device), idx.to(device), grad.to(device)


def _reference(x, idx, grad):
    return torch.zeros(x.shape, dtype=torch.float64).index_add_(0, idx.cpu(), grad.cpu().double())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gather_backward_is_the_fp32_segment_sum_cpu(dtype):
    x, idx, grad = _case("cpu", dtype)
    x.requires_grad_()
    y = gather(x, idx)
    assert torch.equal(y, x.detach()[idx])
    y.backward(grad)
    ref = _reference(x, idx, grad)
    # fp32 accumulation, rounded once to the gradient's dtype.
    tol = {torch.float32: 1e-5, torch.bfloat16: 1e-2}[dtype]
    assert torch.allclose(x.grad.double(), ref, rtol=tol, atol=tol)
    assert (x.grad[-20:] == 0).all()


def test_gather_of_no_rows_has_a_zero_gradient_cpu():
    x = torch.randn(4, 3, 2, requires_grad=True)
    gather(x, torch.zeros(0, dtype=torch.long)).sum().backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gather_backward_on_the_gpu_is_exact_deterministic_and_capturable(dtype):
    x, idx, grad = _case("cuda", dtype, m=200_000, rows=8448, f=256)
    ref = _reference(x, idx, grad)
    out = segment_sum(grad, idx, x.shape[0])
    # fp32 accumulation of a row's n terms (rounding error grows with the partial sums: ~ n * eps32 * the terms'
    # scale), then one rounding to dtype. Rows here have up to ~12k terms, spanning hundreds of blocks.
    n = torch.bincount(idx.cpu(), minlength=x.shape[0]).double()[:, None]
    bound = 2 * n * 2.0**-24 * grad.abs().max().double().cpu() + ref.abs() * {torch.float32: 2.0**-24, torch.bfloat16: 2.0**-8}[dtype]
    assert out.dtype == dtype and ((out.double().cpu() - ref).abs() <= bound).all()
    # Deterministic: a fixed summation order, no atomics.
    assert torch.equal(out, segment_sum(grad, idx, x.shape[0]))

    # Compiled (no graph break) and captured in a CUDA graph, through autograd.
    xs = x.clone().requires_grad_()
    fn = torch.compile(lambda a, i: (gather(a, i).float() * grad.float()).sum(), dynamic=False, fullgraph=True)
    fn(xs, idx).backward()
    eager = xs.grad.clone()
    assert torch.equal(eager, out)
    xs.grad = None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            xs.grad = None
            fn(xs, idx).backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    xs.grad = None
    with torch.cuda.graph(graph):
        fn(xs, idx).backward()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(xs.grad, out)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_segment_sum_skips_out_of_range_and_handles_k_and_one_huge_row():
    """Out-of-range indices contribute nothing; (M, K) indices count each grad row once per occurrence; one row
    owning nearly every entry (the padding rows of the model) is summed like any other."""
    g = torch.Generator().manual_seed(1)
    m, rows, f = 70_000, 50, 96
    idx = torch.randint(0, rows, (m, 3), generator=g)
    idx[torch.rand(m, 3, generator=g) < 0.8] = 7  # one huge row
    idx[:100, 0] = -1
    idx[100:200, 1] = rows + 5
    idx[200:300, 2] = 2**32 + 1  # wraps to an in-range row if narrowed to int32 unclamped
    grad = torch.randn(m, f, generator=g)
    flat = idx.reshape(-1)
    keep = (flat >= 0) & (flat < rows)
    ref = torch.zeros(rows, f, dtype=torch.float64).index_add_(0, flat[keep], grad.double().repeat_interleave(3, 0)[keep])
    out = segment_sum(grad.cuda(), idx.cuda(), rows).cpu().double()
    n = torch.bincount(flat[keep], minlength=rows).double()[:, None]
    assert ((out - ref).abs() <= 2 * n * 2.0**-24 * grad.abs().max() + ref.abs() * 2.0**-24).all()
    assert torch.equal(segment_sum(grad.cuda(), idx.cuda(), rows), segment_sum(grad.cuda(), idx.cuda(), rows))
