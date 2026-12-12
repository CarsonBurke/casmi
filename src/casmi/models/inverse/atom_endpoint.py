"""Physically anchored atom attention for exactly measured fragment / loss pairs."""

import torch
import triton
import triton.language as tl

from casmi import chem

H = chem.MONOISOTOPIC["H"]
E = chem.ELECTRON


def witness(mz, loss, carrier, charge, a, b):
    """CPU oracle on broadcast axes. Bits 1,2,4 encode product, loss and joint support."""
    tol = torch.maximum((mz + loss) * 50e-6, mz.new_tensor(0.02))
    tight = torch.maximum((mz + loss) * 10e-6, mz.new_tensor(0.003))
    value = torch.zeros_like(mz + a, dtype=torch.int32)
    for delta in (carrier, charge * H):
        for h in range(-3, 4):
            dp = (mz - a - delta + charge * E - h * H).abs()
            dl = (loss - b - carrier + delta + h * H).abs()
            value |= (dp <= tol).int() | (dl <= tol).int() * 2 | ((dp <= tight) & (dl <= tight)).int() * 4
    return value.masked_fill((charge.abs() != 1) | (loss <= 0.55), 0)


@triton.jit
def _bits(dp, dl, tol, tight, HYDROGEN: tl.constexpr):
    # Only one integer shift per measurement can fit the instrument tolerance.
    hp = tl.maximum(-3.0, tl.minimum(3.0, tl.floor(dp / HYDROGEN + 0.5)))
    hl = tl.maximum(-3.0, tl.minimum(3.0, tl.floor(-dl / HYDROGEN + 0.5)))
    er = tl.abs(dp - hp * HYDROGEN)
    el = tl.abs(dl + hl * HYDROGEN)
    pair = (er <= tight) & (el <= tight) & (hp == hl)
    return (er <= tol).to(tl.int32) | ((el <= tol).to(tl.int32) << 1) | (pair.to(tl.int32) << 2)


@triton.jit
def _mark(
    IDS,
    OFF,
    U,
    V,
    MASS,
    Q,
    OUT,
    HYDROGEN: tl.constexpr,
    ELECTRON: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0)
    graph = tl.load(IDS + row)
    start = tl.load(OFF + graph)
    stop = tl.load(OFF + graph + 1)
    if start == stop:
        return
    b = row // K
    k = row % K
    p = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.program_id(2) * T + tl.arange(0, T)
    real = start + j < stop
    side = tl.load(MASS + (start + j) * 2, real, other=0.0)
    other = tl.load(MASS + (start + j) * 2 + 1, real, other=0.0)
    u = tl.load(U + start + j, real, other=0).to(tl.int32)
    v = tl.load(V + start + j, real, other=0).to(tl.int32)
    q = Q + (b * P + p) * 4
    mz = tl.load(q, p < P, other=0.0)
    loss = tl.load(q + 1, p < P, other=0.0)
    carrier = tl.load(q + 2, p < P, other=0.0)
    z = tl.load(q + 3, p < P, other=0.0)
    tol = tl.maximum(0.02, (mz + loss) * 50.0e-6)[:, None]
    tight = tl.maximum(0.003, (mz + loss) * 10.0e-6)[:, None]
    valid = ((loss > 0.55) & (tl.abs(z) == 1.0))[:, None] & real[None, :]
    for i in tl.static_range(2):
        a = side if i == 0 else other
        c = other if i == 0 else side
        keep = u if i == 0 else v
        leave = v if i == 0 else u
        prod = (mz + z * ELECTRON)[:, None] - a[None, :]
        lost = loss[:, None] - c[None, :]
        prot = (z * HYDROGEN)[:, None]
        bits = _bits(prod - carrier[:, None], lost, tol, tight, HYDROGEN)
        bits |= _bits(prod - prot, lost - carrier[:, None] + prot, tol, tight, HYDROGEN)
        out = OUT + (((b * P + p) * K + k) * L)[:, None]
        tl.atomic_or(out + keep[None, :], bits & 5, mask=valid & ((bits & 5) != 0), sem="relaxed")
        tl.atomic_or(out + leave[None, :], bits & 2, mask=valid & ((bits & 2) != 0), sem="relaxed")


def marks(table, ids, query, length, swap=False):
    b, p, _ = query.shape
    k = len(ids) // b
    out = torch.zeros((b, p, k, length), device=ids.device, dtype=torch.int32)
    u, v = (table.v, table.u) if swap else (table.u, table.v)
    _mark[(len(ids), triton.cdiv(p, 32), triton.cdiv(length, 16))](
        ids.contiguous(),
        table.offsets,
        u,
        v,
        table.mass,
        query.contiguous(),
        out,
        H,
        E,
        k,
        p,
        length,
        32,
        16,
        num_warps=2,
    )
    return out


@triton.jit
def _apply(X, M, Y, N: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr):
    # Four heads share a single packed witness per ion and atom.
    b = tl.program_id(1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    mask = j < N
    m = tl.load(M + b * N + j, mask, other=0)
    for h in tl.static_range(4):
        i = (4 * b + h) * N + j
        x = tl.load(X + i, mask, other=0.0).to(tl.float32)
        if h > 0:
            value = 7.0 if h == 3 else 4.0
            x += tl.where((m & (1 << (h - 1))) != 0, value * SCALE, 0.0)
        tl.store(Y + i, x, mask)


class Bias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, scale):
        x = x.contiguous()
        b, h, p, k, length = x.shape
        if h != 4 or mask.shape != (b, p, k, length) or mask.device != x.device:
            raise ValueError("invalid physical axes")
        y = torch.empty_like(x)
        n = p * k * length
        _apply[(triton.cdiv(n, 512), b)](x, mask.contiguous(), y, n, 512, scale)
        return y

    @staticmethod
    def backward(ctx, dy):
        return dy, None, None
