"""Differentiable component laws for signed postorder forests."""

from functools import cache
from pathlib import Path

import numpy as np
import torch

SOURCE = Path(__file__).with_suffix(".cu")


@cache
def _module(device):
    import cupy as cp

    with cp.cuda.Device(device):
        code = cp.RawModule(code=SOURCE.read_text(), options=("--std=c++17",))
        return {name: code.get_function(name) for name in ("forward", "backward")}


def launch(name, shape, *buffers):
    import cupy as cp

    b, length, nf = shape
    lanes = 32 if length <= 96 else 16
    grid = ((nf + lanes - 1) // lanes, b)
    args = tuple(np.uint64(0 if t is None else t.data_ptr()) for t in buffers)
    kernel = _module(buffers[0].device.index)[name]
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    kernel(
        grid, (lanes,), (*args, np.int32(length), np.int32(nf)), shared_mem=16 * length * lanes, stream=stream
    )


class _Component(torch.autograd.Function):
    @staticmethod
    def forward(ctx, phase, charge, keep, parent, training):
        b, length, nf = phase.shape
        out = phase.new_empty((b, nf))
        store = phase.new_empty((b, length, 2, nf, 2)) if training else None
        launch("forward", phase.shape, phase, charge, keep, parent, out, store)
        if training:
            ctx.save_for_backward(phase, charge, keep, parent, store)
        return out

    @staticmethod
    def backward(ctx, grad):
        phase, charge, keep, parent, store = ctx.saved_tensors
        b, length, nf = phase.shape
        lanes = 32 if length <= 96 else 16
        partial = charge.new_empty((b, length, (nf + lanes - 1) // lanes, 2))
        dz = torch.empty_like(phase) if ctx.needs_input_grad[0] else None
        launch(
            "backward",
            phase.shape,
            phase,
            charge,
            keep,
            parent,
            grad.resolve_conj().contiguous(),
            store,
            partial,
            dz,
        )
        dq, dk = partial.sum(2).unbind(-1)
        return dz, dq, dk, None, None


def polynomial(phase, charge, keep, parent):
    """[batch,atoms,frequencies] complex atom factors, [batch,atoms] node and edge probabilities."""
    if (
        phase.ndim != 3
        or min(phase.shape) < 1
        or phase.shape[1] > 128
        or phase.shape[0] > 65535
        or phase.numel() >= 2**30
        or not phase.is_cuda
        or phase.dtype != torch.complex64
        or any(t.shape != phase.shape[:2] or t.device != phase.device for t in (charge, keep, parent))
        or charge.dtype != torch.float32
        or keep.dtype != torch.float32
        or parent.dtype != torch.int32
    ):
        raise ValueError("invalid device, shape or dtype")
    return _Component.apply(
        phase.resolve_conj().contiguous(),
        charge.contiguous(),
        keep.contiguous(),
        parent.contiguous(),
        torch.is_grad_enabled() and (phase.requires_grad or charge.requires_grad or keep.requires_grad),
    )
