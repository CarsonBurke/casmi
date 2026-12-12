"""Preserve the released reader's output, gradients and intervention contract."""

import pytest
import torch
from test_inverse_path_reader import fixture

from casmi.inverse import path_fast, path_ops, path_reader


@pytest.mark.parametrize("arm", path_reader.ARMS)
@pytest.mark.parametrize("remove", [None, "ring", "chain", "all"])
@pytest.mark.parametrize("flip", [False, True])
def test_identical_physical_word_gradients(arm, remove, flip):
    args = fixture()
    old = path_reader.Reader(arm)
    new = path_fast.Reader(arm)
    # Exercise the nonzero chemical and posterior paths, zeroed on construction.
    with torch.no_grad():
        for parameter in old.parameters():
            parameter.uniform_(-0.15, 0.15)
    new.load_state_dict(old.state_dict())
    a = old(*args, remove=remove, flip=flip)
    b = new(*args, remove=remove, flip=flip)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    grad = torch.tensor([[0.75, -0.25]])
    a.backward(grad)
    b.backward(grad)
    for name, p in old.named_parameters():
        q = new.get_parameter(name)
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("width", [8, 16, 32])
def test_many_shared_endpoints_accumulate_in_fp32(width):
    x = torch.zeros(3, width, dtype=torch.bfloat16, requires_grad=True)
    edges = torch.tensor([[1, 0], [1, 2]], dtype=torch.int32).repeat(750, 1)
    y = path_ops.pair_sum(x, edges)
    grad = torch.ones_like(y)
    (dst,) = torch.autograd.grad(y, x, grad)
    expected = torch.tensor([750.0, 1500.0, 750.0])[:, None].expand_as(dst).bfloat16()
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_weighted_scatter_and_residual():
    key = torch.tensor([1, 1, 2, 1, 3], dtype=torch.int32)
    x = torch.randn((5, 8), requires_grad=True)
    weight = torch.rand(5, requires_grad=True)
    y = path_ops.gather(path_ops.pool(key, x, 4, weight), key) - weight[:, None] * x
    expected = torch.stack(
        [sum((x[j] * weight[j] for j in range(5) if i != j and key[i] == key[j]), 0 * x[0]) for i in range(5)]
    )
    torch.testing.assert_close(y, expected)
    seed = torch.randn_like(y)
    g = torch.autograd.grad(y, (x, weight), seed)
    ref = torch.autograd.grad(expected, (x, weight), seed)
    torch.testing.assert_close(g, ref)


def test_empty_invalid_addresses():
    x = torch.randn(5, 8, requires_grad=True)
    empty = torch.empty(0, dtype=torch.int32)
    y = path_ops.gather(x, empty)
    assert y.shape == (0, 8) and not path_ops.pool(empty, y, 4).any()
    with pytest.raises(ValueError, match="one row"):
        path_ops.gather(x, empty[:, None])
    with pytest.raises(ValueError, match="two directed"):
        path_ops.pair_sum(x, empty)
    with pytest.raises(ValueError, match="posterior"):
        path_ops.pool(empty, y, 4, torch.randn(2))
    with pytest.raises(ValueError, match="inconsistent"):
        path_ops.pool(empty, x, 4)
