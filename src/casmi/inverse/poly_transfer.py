"""Register stack specialization for the signed molecular postorders (stack at most 5)."""

from functools import cache
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import poly_cuda, poly_stack

SOURCE = Path(__file__).with_suffix(".cu")


@cache
def _module(device):
    import cupy as cp

    with cp.cuda.Device(device):
        module = cp.RawModule(
            code=poly_cuda.SOURCE.read_text()
            + "\n"
            + poly_stack.SOURCE.read_text()
            + "\n"
            + SOURCE.read_text(),
            options=("--std=c++17",),
        )
        return {k: module.get_function("move_" + k) for k in ("forward", "backward")}


def launch(name, *buffers):
    import cupy as cp

    phase = buffers[0]
    b, n = buffers[1].shape
    f = phase.size(1)
    kernel = _module(phase.device.index)[name]
    args = tuple(np.uint64(0 if t is None else t.data_ptr()) for t in buffers)
    kernel(
        ((f + 127) // 128, b),
        (128,),
        (*args, np.int32(n), np.int32(f)),
        stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    )


class _Transfer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, training, *args):
        phase, mass = args[:2]
        b, n = mass.shape
        f = phase.size(1)
        out = phase.new_empty((b, f))
        tape = phase.new_empty((b, n, 2, f, 2)) if training else None
        launch("forward", *args, out, tape)
        if training:
            ctx.save_for_backward(*args, tape)
        return out

    @staticmethod
    def backward(ctx, grad):
        phase, mass, q, *_ = ctx.saved_tensors
        partial = q.new_empty((*mass.shape, (phase.size(1) + 31) // 32, 4))
        *args, tape = ctx.saved_tensors
        launch("backward", *args, grad.resolve_conj().contiguous(), tape, partial)
        d = partial.sum(2)
        return None, None, None, d[..., 0], d[..., 1], None, None, d[..., 2:], None


def polynomial(phase, mass, charge, keep, children, size, exchange, hydrogen):
    """One certified postorder per row. Both frequency tables are fixed."""
    args = (phase, mass, charge, keep, children, size, exchange, hydrogen)
    if (
        phase.ndim != 2
        or mass.ndim != 2
        or min(*phase.shape, *mass.shape) < 1
        or mass.size(1) > 128
        or mass.size(0) > 65535
        or mass.numel() * phase.size(1) >= 2**30
        or phase.numel() >= 2**31
        or phase.requires_grad
        or hydrogen.requires_grad
        or phase.dtype != torch.complex64
        or hydrogen.dtype != phase.dtype
        or not phase.is_cuda
        or hydrogen.shape != phase.shape[1:]
        or not all(t.device == phase.device and t.is_contiguous() for t in args)
        or any(t.shape != mass.shape for t in (charge, keep, children))
        or size.shape != mass.shape[:1]
        or exchange.shape != (*mass.shape, 2)
        or any(t.dtype != torch.int32 for t in (mass, children, size))
        or any(t.dtype != torch.float32 for t in (charge, keep, exchange))
    ):
        raise ValueError("bad transfer inputs")
    training = torch.is_grad_enabled() and any(t.requires_grad for t in (charge, keep, exchange))
    return _Transfer.apply(training, phase.resolve_conj(), *args[1:-1], hydrogen.resolve_conj())
