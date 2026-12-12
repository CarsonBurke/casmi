"""CUDA interpreter for compiled, signed molecular connectivity circuits."""

from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from casmi.inverse import poly_cuda

SOURCE = Path(__file__).with_suffix(".cu")


class Schedule(NamedTuple):
    code: torch.Tensor
    ranges: torch.Tensor
    slots: int
    saved: int


@cache
def _module(device):
    import cupy as cp

    with cp.cuda.Device(device):
        module = cp.RawModule(
            code=poly_cuda.SOURCE.read_text() + "\n" + SOURCE.read_text(), options=("--std=c++17",)
        )
        return {k: module.get_function("cluster_" + k) for k in ("forward", "backward")}


def launch(name, schedule, *buffers):
    import cupy as cp

    phase, mass = buffers[:2]
    b, n = mass.shape
    f = phase.size(1)
    kernel = _module(phase.device.index)[name]
    args = tuple(np.uint64(0 if t is None else t.data_ptr()) for t in buffers)
    kernel(
        ((f + 31) // 32, b),
        (32,),
        (*args, np.int32(n), np.int32(f), np.int32(schedule.saved)),
        shared_mem=32 * 16 * schedule.slots,
        stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    )


class _Circuit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, training, schedule, *args):
        phase, mass = args[:2]
        b = len(mass)
        f = phase.size(1)
        y = phase.new_empty((b, f))
        tape = phase.new_empty((b, schedule.saved, f, 2)) if training else None
        launch("forward", schedule, *args, schedule.code, schedule.ranges, y, tape)
        if training:
            ctx.schedule = schedule
            ctx.save_for_backward(*args, tape)
        return y

    @staticmethod
    def backward(ctx, grad):
        *args, tape = ctx.saved_tensors
        phase, mass, q = args[:3]
        b, n = mass.shape
        tiles = (phase.size(1) + 31) // 32
        partial = q.new_zeros((b, 2 * n, tiles, 4))
        s = ctx.schedule
        launch("backward", s, *args, s.code, s.ranges, grad.resolve_conj().contiguous(), tape, partial)
        d = partial.sum(2)
        return None, None, None, None, d[:, :n, 0], d[:, :, 1], d[:, :, 2:], None


def polynomial(schedule, phase, mass, charge, keep, rates, hydrogen):
    """Use only authenticated instruction ranges within compile-time allocation bounds."""
    b, n = mass.shape
    code, ranges, slots, saved = schedule
    if (
        not (phase.ndim == 2 and min(phase.shape) > 0 and 0 < b <= 65535 and 0 < n <= 128)
        or not (0 < slots <= 96 and 0 < saved <= 65535 and b * saved * phase.size(1) < 2**31)
        or code.dtype != torch.int64
        or code.ndim != 1
        or ranges.dtype != torch.int32
        or ranges.shape != (b, 2)
        or phase.requires_grad
        or hydrogen.requires_grad
        or phase.dtype != torch.complex64
        or phase.dtype != hydrogen.dtype
        or hydrogen.shape != phase.shape[1:]
        or mass.dtype != torch.int32
        or charge.shape != mass.shape
        or keep.shape != (b, 2 * n)
        or rates.shape != (b, 2 * n, 2)
        or any(t.dtype != torch.float32 for t in (charge, keep, rates))
        or not phase.is_cuda
        or not all(
            t.is_contiguous() and t.device == phase.device
            for t in (code, ranges, phase, mass, charge, keep, rates, hydrogen)
        )
    ):
        raise ValueError("invalid cluster circuit inputs")
    training = torch.is_grad_enabled() and any(x.requires_grad for x in (charge, keep, rates))
    return _Circuit.apply(
        training, schedule, phase.resolve_conj(), mass, charge, keep, rates, hydrogen.resolve_conj()
    )
