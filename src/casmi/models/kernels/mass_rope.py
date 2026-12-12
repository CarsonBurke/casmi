"""Fused forward and first adjoint of the axial MassRoPE rotation."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_kernel(
    X, C, S, Y, N: tl.constexpr, H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    REPEAT: tl.constexpr, XS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
    YS: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Visit in the axial projection's physical order (B, P, H, D).
    d = i % D
    h = i // D % H
    p = i // (D * H) % P
    b = i // (D * H * P)
    swap = tl.where(d < D // 4, d + D // 4, tl.where(d < D // 2, d - D // 4, d))
    xb = b * XS[0] + h * XS[1] + p * XS[2]
    cb = b // REPEAT * CS[0] + h * CS[1] + p * CS[2]
    sb = b // REPEAT * SS[0] + h * SS[1] + p * SS[2]
    x1 = tl.load(X + xb + d * XS[3], i < N, 0).to(tl.float32)
    x2 = tl.load(X + xb + swap * XS[3], i < N, 0).to(tl.float32)
    c = tl.load(C + cb + d * CS[3], i < N, 0)
    s = tl.load(S + sb + (swap if BACKWARD else d) * SS[3], i < N, 0)
    yb = b * YS[0] + h * YS[1] + p * YS[2]
    tl.store(Y + yb + d * YS[3], x1 * c + x2 * s, i < N)


def _rotate(x, cos, sin, repeat, backward):
    # The projection has a gap for Q/K/V in each input row but no padding
    # inside each head. Match the eager TensorIterator result's dense order.
    b, h, p, d = x.shape
    strides = (p * h * d, d, h * d, 1)
    out = torch.empty_strided((b, h, p, d), strides, device=x.device, dtype=x.dtype)
    if x.numel():
        _rotate_kernel[(triton.cdiv(x.numel(), 512),)](
            x, cos, sin, out, x.numel(), h, p, d, repeat, x.stride(), cos.stride(), sin.stride(), out.stride(),
            backward, BLOCK=512, enable_fp_fusion=False,
        )
    return out


class _AxialRotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, repeat):
        ctx.save_for_backward(cos, sin)
        ctx.repeat = repeat
        return _rotate(x, cos, sin, repeat, False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return _rotate(grad, cos, sin, ctx.repeat, True), None, None, None


def axial_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, repeat: int) -> torch.Tensor:
    """Rotate packed projection heads, sharing fixed fp32 angle tables across candidates."""
    return _AxialRotate.apply(x, cos, sin, repeat)
