import pytest
import torch

from casmi.models.isoformer.model import MassRoPE
from casmi.models.kernels.mass_rope import axial_rotate


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_axial_rotation_matches_eager_values_and_adjoint(dtype):
    dev = torch.device("cuda")
    b, k, p, h, d = 3, 8, 19, 4, 32
    projection = torch.randn(b * k, p, 3, h, d, device=dev, dtype=dtype)
    x = projection[:, :, 1].permute(0, 2, 1, 3).requires_grad_()
    rope = MassRoPE(h, d).to(dev)
    cos, sin = rope.angles(torch.rand(b, p, device=dev) * 1900)
    eager = rope.apply(x, cos.repeat_interleave(k, dim=0), sin.repeat_interleave(k, dim=0))
    fused = axial_rotate(x, cos, sin, k)
    assert fused.stride() == eager.stride()
    assert torch.equal(fused, eager)
    grad = torch.randn_like(eager).contiguous()
    (eager_grad,) = torch.autograd.grad(eager, x, grad)
    (fused_grad,) = torch.autograd.grad(fused, x, grad)
    assert torch.equal(fused_grad, eager_grad)
