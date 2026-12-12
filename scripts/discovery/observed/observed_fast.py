"""Single Structure projection on binary drawings with full-precision reductions.

No compilation or imports from the fitting tree are required. The signed
runtime supplies the existing checkpoint, owner and candidate ordering.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice

WIDTH = 1152
BITS = 9216
HIDDEN = 1024
TILE = 8192


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def precision():
    """Tensor instructions use FP16 operands and FP32 accumulators. Restore caller policy."""
    old = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = old


def lookup(query):
    """One score per byte value at each physical byte position for each measured query."""
    byte = torch.arange(256, device=query.device)
    shift = torch.arange(7, -1, -1, device=query.device)
    terms = ((byte[:, None] >> shift) & 1).float()
    return (query[:, :BITS].contiguous().view(-1, 8) @ terms.T).view(len(query), WIDTH, 256)


@triton.jit
def _expand(PACK, BITS_OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(PACK + (row >> 3), row < N, 0)
    live = (val.to(tl.int32) >> (7 - (row & 7))) & 1
    tl.store(BITS_OUT + row, live, row < N)


@triton.jit
def _cosine(PACK, OWNERS, LUT, SCORE, N, W: tl.constexpr, BLOCK: tl.constexpr):
    row, owner = tl.program_id(0), tl.program_id(1)
    q = tl.load(OWNERS + owner).to(tl.int64)
    j = tl.arange(0, BLOCK)
    val = tl.load(PACK + row * W + j, j < W, 0).to(tl.int32)
    active = tl.sum(libdevice.popc(val), 0)
    contribution = tl.load(LUT + (q * W + j) * 256 + val, val != 0, 0.0)
    price = tl.sum(contribution, 0) * tl.rsqrt(tl.maximum(active, 1).to(tl.float32))
    tl.store(SCORE + owner * N + row, price)


def expand(packed):
    bits = packed.new_empty((len(packed), BITS), dtype=torch.float16)
    _expand[(triton.cdiv(bits.numel(), 1024),)](packed, bits, bits.numel(), 1024)
    return bits


def explicit(packed, owners, lut):
    price = lut.new_empty((len(owners), len(packed)))
    _cosine[(len(packed), len(owners))](packed, owners, lut, price, len(packed), WIDTH, 2048)
    return price


class Affine:
    """Floating weights for one linear map. Optional first-order roundoff compensation."""

    def __init__(self, layer, split):
        self.high = layer.weight.half().T
        self.low = ((layer.weight - self.high.T.float()) * 2048).half().T if split else None
        self.bias = layer.bias

    def __call__(self, value):
        hi = value.half()
        result = torch.mm(hi, self.high, out_dtype=torch.float32)
        if self.low is not None:
            result.add_(torch.mm(hi, self.low, out_dtype=torch.float32), alpha=1 / 2048)
            if value.dtype != torch.float16:
                lo = ((value - hi.float()) * 2048).half()
                result.add_(torch.mm(lo, self.high, out_dtype=torch.float32), alpha=1 / 2048)
        return result.add_(self.bias)


class Projector:
    """Retain all nonlinearities, normalization parameters and decomposition coefficients."""

    def __init__(self, model, query, lut, *, split=False):
        require(not model.training and query.device.type == "cuda", "expected CUDA eval model")
        require(query.shape[1] == BITS + HIDDEN and query.dtype == torch.float32, "wrong inverse shape")
        require(lut.shape == (len(query), WIDTH, 256) and lut.is_contiguous(), "bad byte lookup")
        structure = model.structure
        require(
            tuple(structure[0].weight.shape) == (HIDDEN, BITS) and len(structure[2].block) == 5,
            "unexpected Structure layers",
        )
        self.first = Affine(structure[0], split)
        self.norm = structure[1]
        self.inner = structure[2].block[0]
        self.up = Affine(structure[2].block[1], split)
        self.down = Affine(structure[2].block[4], split)
        self.out = structure[3]
        self.query = query[:, BITS:].contiguous()
        self.lut = lut

    def __call__(self, packed, owners):
        require(
            packed.shape[1:] == (WIDTH,) and packed.is_contiguous() and packed.dtype == torch.uint8,
            "expected packed MSB-first bytes",
        )
        require(owners.ndim == 1 and owners.is_contiguous(), "expected consecutive query indices")
        with torch.cuda.device(packed.device):
            raw = self.first(expand(packed))
            hidden = self.norm(raw)
            residual = self.down(F.silu(self.up(self.inner(hidden))))
            code = F.normalize(self.out(hidden + residual))
            learned = self.query.index_select(0, owners) @ code.T
            return learned.add_(explicit(packed, owners, self.lut))
