"""Register stack specialization for the signed molecular postorders (stack at most 5)."""

from functools import cache
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import poly_cuda

SOURCE = Path(__file__).with_suffix(".cu")


@cache
def _module(device):
    import cupy as cp

    with cp.cuda.Device(device):
        module = cp.RawModule(
            code=poly_cuda.SOURCE.read_text() + "\n" + SOURCE.read_text(), options=("--std=c++17",)
        )
        return {k: module.get_function("stack_" + k) for k in ("forward", "backward")}


def launch(name, *buffers):
    import cupy as cp

    phase = buffers[0]
    b, n, f = phase.shape
    kernel = _module(phase.device.index)[name]
    args = tuple(np.uint64(0 if t is None else t.data_ptr()) for t in buffers)
    kernel(
        ((f + 127) // 128, b),
        (128,),
        (*args, np.int32(n), np.int32(f)),
        stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    )


class _Stack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, phase, q, k, parent, children, size, training):
        b, n, f = phase.shape
        out = phase.new_empty((b, f))
        store = phase.new_empty((b, n, 2, f, 2)) if training else None
        launch("forward", phase, q, k, parent, children, size, out, store)
        if training:
            ctx.save_for_backward(phase, q, k, parent, children, size, store)
        return out

    @staticmethod
    def backward(ctx, grad):
        phase, q, k, parent, children, size, store = ctx.saved_tensors
        b, n, f = phase.shape
        partial = q.new_empty((b, n, (f + 31) // 32, 2))
        dz = torch.empty_like(phase) if ctx.needs_input_grad[0] else None
        launch(
            "backward",
            phase,
            q,
            k,
            parent,
            children,
            size,
            grad.resolve_conj().contiguous(),
            store,
            partial,
            dz,
        )
        dq, dk = partial.sum(2).unbind(-1)
        return dz, dq, dk, None, None, None, None


def polynomial(phase, charge, keep, parent, children, size):
    """Only for a certified single postorder tree per row, with trailing padding."""
    if (
        phase.ndim != 3
        or min(phase.shape) < 1
        or phase.shape[1] > 128
        or phase.shape[0] > 65535
        or phase.numel() >= 2**30
        or phase.dtype != torch.complex64
        or not phase.is_cuda
        or not all(
            t.device == phase.device and t.is_contiguous()
            for t in (phase, charge, keep, parent, children, size)
        )
        or any(t.shape != phase.shape[:2] for t in (charge, keep, parent, children))
        or size.shape != (len(phase),)
        or size.dtype != torch.int32
        or parent.dtype != torch.int32
        or children.dtype != torch.int32
        or charge.dtype != torch.float32
        or keep.dtype != torch.float32
    ):
        raise ValueError("bad stack inputs")
    return _Stack.apply(
        phase.resolve_conj(),
        charge,
        keep,
        parent,
        children,
        size,
        torch.is_grad_enabled() and (phase.requires_grad or charge.requires_grad or keep.requires_grad),
    )
