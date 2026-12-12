import pytest
import torch
import torch.utils._triton  # conftest clears its capability cache before CUDA tests

from casmi.inverse import path_kernels, path_ops


def _run(ops, rows, edge, values, weight, direction, seeds):
    key = edge[:, 0]
    x = ops.gather(rows, edge[:, 1])
    pair = ops.pair_sum(rows, edge)
    a = ops.pool(key, values, len(rows), weight)
    b = ops.pool(key, values, len(rows))
    out = x + pair, a + b
    gradients = torch.autograd.grad(out, (rows, values, weight), (direction, seeds))
    return (*out, *gradients)


def _case(width, dtype, device):
    # Dyadic values make exact equality meaningful even with atomic additions.
    torch.manual_seed(7803)

    def signed(n, d=width):
        return (torch.randint(-8, 8, (n, d), device=device) / 8).to(dtype).requires_grad_()

    e, r = 717, 19
    edge = torch.randint(0, r, (e, 2), device=device, dtype=torch.int32)
    edge[:330] = 0
    edge[r : 2 * r, 0] = 1
    edge[2 * r : 3 * r, 1] = 1
    edge[-7:] = r - 1
    args = (
        signed(r),
        edge,
        signed(e),
        signed(e, 1).flatten().float(),
        signed(e).detach(),
        signed(r).detach().float(),
    )
    actual = _run(path_kernels, *args)
    expected = _run(path_ops, *args)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_weighted_fallback():
    _case(16, torch.bfloat16, "cpu")
    _case(11, torch.float32, "cpu")
    x = torch.zeros((7, 8))
    edge = torch.zeros((0, 2), dtype=torch.int32)
    assert path_kernels.pair_sum(x, edge).shape == (0, 8)
    with pytest.raises(ValueError, match="links"):
        path_kernels.pair_sum(x, edge[:, :1])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "width,dtype",
    [
        (8, torch.bfloat16),
        (16, torch.bfloat16),
        (32, torch.bfloat16),
        (8, torch.float32),
        (16, torch.float16),
    ],
)
def test_cuda_messages_and_adjoints(width, dtype):
    _case(width, dtype, "cuda")


@pytest.mark.gpu
def test_cuda_invalid_or_empty():
    x = torch.ones((7, 8), dtype=torch.bfloat16, device="cuda")
    edge = torch.zeros((0, 2), dtype=torch.int32, device="cuda")
    assert path_kernels.pair_sum(x, edge).shape == (0, 8)
    bad = torch.tensor([-1, 1, 7], dtype=torch.int32, device="cuda")
    y = path_kernels.gather(x, bad)
    assert y.isfinite().all(1).tolist() == [False, True, False]
    assert not path_kernels.pool(bad, x[:3], len(x)).isfinite().all()
