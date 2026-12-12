"""Implicit paired cuts. No candidate × ion × edge-pair materialization."""

import torch
import triton
import triton.language as tl

from casmi.inverse import atom_endpoint as first


@triton.jit
def _boundary(i, j, SPAN, U, V, MASS, real):
    si = tl.load(SPAN + i, real, other=0).to(tl.int32)
    sj = tl.load(SPAN + j, real, other=0).to(tl.int32)
    # Retain the component containing the other edge.
    inside = ((sj & 127) >= (si & 127)) & ((sj & 127) <= ((si >> 7) & 127))
    keep_v = inside == ((si & 16384) != 0)
    u = tl.load(U + i, real, other=0).to(tl.int32)
    v = tl.load(V + i, real, other=0).to(tl.int32)
    loss = tl.load(MASS + i * 2 + (~keep_v).to(tl.int32), real, other=0.0)
    return tl.where(keep_v, v, u), tl.where(keep_v, u, v), loss


@triton.jit
def _match(dp, dl, tol, tight, H: tl.constexpr):
    a = tl.maximum(-6.0, tl.minimum(6.0, tl.floor(dp / H + 0.5)))
    b = tl.maximum(-6.0, tl.minimum(6.0, tl.floor(-dl / H + 0.5)))
    ep = tl.abs(dp - a * H)
    el = tl.abs(dl + b * H)
    return (
        ((ep <= tol).to(tl.int32) << 3)
        | ((el <= tol).to(tl.int32) << 4)
        | (((a == b) & (ep <= tight) & (el <= tight)).to(tl.int32) << 5)
    )


@triton.jit
def _cuts(
    IDS,
    OFF,
    U,
    V,
    MASS,
    TOTAL,
    SPAN,
    LAYOUT,
    PAIRS,
    RING_OFF,
    PRE,
    TRI,
    Q,
    OUT,
    H: tl.constexpr,
    E: tl.constexpr,
    RING: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0)
    graph = tl.load(IDS + row)
    if RING:
        base = tl.load(RING_OFF + graph)
        begin = tl.load(LAYOUT + 2 * graph)
        count = tl.load(LAYOUT + 2 * graph + 1)
    else:
        base = tl.load(OFF + graph)
        ne = tl.load(OFF + graph + 1) - base
        count = ne * (ne - 1) // 2
    if count == 0:
        return
    total = tl.load(TOTAL + graph)
    b = row // K
    k = row % K
    p = tl.program_id(1) * B + tl.arange(0, B)
    q = Q + (b * P + p) * 4
    mz = tl.load(q, p < P, other=0.0)
    loss = tl.load(q + 1, p < P, other=0.0)
    carrier = tl.load(q + 2, p < P, other=0.0)
    z = tl.load(q + 3, p < P, other=0.0)
    tol = tl.maximum(0.020, (mz + loss) * 50.0e-6)[:, None]
    tight = tl.maximum(0.003, (mz + loss) * 10.0e-6)[:, None]
    supported = (loss > 0.55) & (tl.abs(z) == 1.0)
    out = OUT + (((b * P + p) * K + k) * L)[:, None]
    for step in tl.range(0, count, T):
        idx = step + tl.arange(0, T)
        real = idx < count
        if RING:
            packed = tl.load(PAIRS + begin + idx, real, other=0).to(tl.int32)
        else:
            packed = tl.load(TRI + idx, real, other=0).to(tl.int32)
        i = base + (packed & 255)
        j = base + ((packed >> 8) & 255)
        if RING:
            u = tl.load(U + i, real, other=0).to(tl.int32)
            v = tl.load(V + i, real, other=0).to(tl.int32)
            w = tl.load(V + j, real, other=0).to(tl.int32)
            x = tl.load(U + j, real, other=0).to(tl.int32)
            mass = tl.load(PRE + i, real, other=0.0) - tl.load(PRE + j, real, other=0.0)
            lost = total - mass
        else:
            u, v, left = _boundary(i, j, SPAN, U, V, MASS, real)
            w, x, right = _boundary(j, i, SPAN, U, V, MASS, real)
            lost = left + right
            mass = total - lost
        for flip in tl.static_range(2 if RING else 1):
            a = mass if flip == 0 else lost
            c = lost if flip == 0 else mass
            dp = (mz + z * E)[:, None] - a[None, :]
            dl = loss[:, None] - c[None, :]
            prot = (z * H)[:, None]
            bits = _match(dp - carrier[:, None], dl, tol, tight, H)
            bits |= _match(dp - prot, dl - carrier[:, None] + prot, tol, tight, H)
            valid = supported[:, None] & real[None, :]
            pos = valid & ((bits & 40) != 0)
            neg = valid & ((bits & 16) != 0)
            ku = u if flip == 0 else v
            kw = w if flip == 0 else x
            lv = v if flip == 0 else u
            lx = x if flip == 0 else w
            tl.atomic_or(out + ku[None, :], bits & 40, mask=pos, sem="relaxed")
            tl.atomic_or(out + kw[None, :], bits & 40, mask=pos, sem="relaxed")
            tl.atomic_or(out + lv[None, :], bits & 16, mask=neg, sem="relaxed")
            tl.atomic_or(out + lx[None, :], bits & 16, mask=neg, sem="relaxed")


def triangle(device):
    i, j = torch.tril_indices(128, 128, -1, device=device)
    return (i + 256 * j).to(torch.int16)


def extend(out, one, two, tri, ids, query, limit=None):
    b, p, k, n = out.shape
    for ring in (False, True):
        if limit is not None and ring != limit:
            continue
        edges = two if ring else one
        _cuts[(len(ids), triton.cdiv(p, 32))](
            ids.contiguous(),
            one.offsets,
            edges.u,
            edges.v,
            one.mass,
            one.total,
            two.span,
            two.layout,
            two.pairs,
            two.offsets,
            two.prefix,
            tri,
            query.contiguous(),
            out,
            first.H,
            first.E,
            ring,
            k,
            p,
            n,
            32,
            16,
            num_warps=2,
        )
    return out


@triton.jit
def _apply(X, M, Y, N: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    ok = j < N
    m = tl.load(M + b * N + j, ok, other=0)
    for h in tl.static_range(4):
        addr = (4 * b + h) * N + j
        x = tl.load(X + addr, ok, other=0.0).to(tl.float32)
        if h > 0:
            value = 7.0 if h == 3 else 4.0
            weak = tl.where((m & (1 << (h + 2))) != 0, (value - 2.0) * SCALE, 0.0)
            x += tl.where((m & (1 << (h - 1))) != 0, value * SCALE, weak)
        tl.store(Y + addr, x, ok)


class Bias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, scale):
        x = x.contiguous()
        b, h, p, k, n = x.shape
        if h != 4 or mask.shape != (b, p, k, n) or mask.device != x.device:
            raise ValueError("invalid paired axes")
        y = torch.empty_like(x)
        _apply[(triton.cdiv(p * k * n, 512), b)](x, mask.contiguous(), y, p * k * n, 512, scale)
        return y

    @staticmethod
    def backward(ctx, dy):
        return dy, None, None
