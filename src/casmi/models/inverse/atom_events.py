"""Differentiable sums over connected fragments, retaining both sides of each cut."""

import torch
import triton
import triton.language as tl

from casmi.inverse.atom_endpoint import E, H
from casmi.inverse.atom_segment import _boundary


@triton.jit
def _weight(dp, dl, tol, tight, SHIFT: tl.constexpr, HY: tl.constexpr):
    # Each side votes for its closest feasible hydrogen shift. Agreement
    # within tight tolerance receives a separate bonus, only once per path.
    h = tl.floor(dp / HY + 0.5)
    g = tl.floor(-dl / HY + 0.5)
    ep = tl.abs(dp - h * HY)
    el = tl.abs(dl + g * HY)
    a = (ep <= tol) & (tl.abs(h) <= SHIFT)
    b = (el <= tol) & (tl.abs(g) <= SHIFT)
    both = a & b & (h == g) & (ep <= tight) & (el <= tight)
    return (a.to(tl.float32) + 2.0 * both) / (1.0 + tl.abs(h)) + b.to(tl.float32) / (1.0 + tl.abs(g))


@triton.jit
def _events(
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
    POT,
    OUT,
    GRAD,
    HY: tl.constexpr,
    EL: tl.constexpr,
    KIND: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0)
    graph = tl.load(IDS + row)
    if KIND == 2:
        base = tl.load(RING_OFF + graph)
        begin = tl.load(LAYOUT + 2 * graph)
        count = tl.load(LAYOUT + 2 * graph + 1)
    else:
        base = tl.load(OFF + graph)
        ne = tl.load(OFF + graph + 1) - base
        count = ne if KIND == 0 else ne * (ne - 1) // 2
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
    out = OUT + (((b * K + k) * P + p) * 24 + KIND * 8)[:, None]
    addr = (((4 * b * P + p) * K + k) * N)[:, None]
    for step in tl.range(0, count, T):
        idx = step + tl.arange(0, T)
        real = idx < count
        if KIND == 0:
            i = base + idx
            u = tl.load(U + i, real, 0).to(tl.int32)
            v = tl.load(V + i, real, 0).to(tl.int32)
            mass = tl.load(MASS + 2 * i, real, 0.0)
            lost = tl.load(MASS + 2 * i + 1, real, 0.0)
        else:
            if KIND == 2:
                packed = tl.load(PAIRS + begin + idx, real, 0).to(tl.int32)
            else:
                packed = tl.load(TRI + idx, real, 0).to(tl.int32)
            i = base + (packed & 255)
            j = base + ((packed >> 8) & 255)
            if KIND == 2:
                u = tl.load(U + i, real, 0).to(tl.int32)
                v = tl.load(V + i, real, 0).to(tl.int32)
                w = tl.load(V + j, real, 0).to(tl.int32)
                x = tl.load(U + j, real, 0).to(tl.int32)
                mass = tl.load(PRE + i, real, 0.0) - tl.load(PRE + j, real, 0.0)
                lost = total - mass
            else:
                u, v, left = _boundary(i, j, SPAN, U, V, MASS, real)
                w, x, right = _boundary(j, i, SPAN, U, V, MASS, real)
                lost = left + right
                mass = total - lost
        for flip in tl.static_range(1 if KIND == 1 else 2):
            a = mass if flip == 0 else lost
            c = lost if flip == 0 else mass
            dp = (mz + z * EL)[:, None] - a[None, :]
            dl = loss[:, None] - c[None, :]
            prot = (z * HY)[:, None]
            wt = tl.maximum(
                _weight(dp - carrier[:, None], dl, tol, tight, 3 if KIND == 0 else 6, HY),
                _weight(dp - prot, dl - carrier[:, None] + prot, tol, tight, 3 if KIND == 0 else 6, HY),
            )
            hit = supported[:, None] & real[None, :] & (wt > 0.0)
            if tl.max(hit.to(tl.int32)) != 0:
                dest = out + (idx * 0)[None, :]
                if not BACK:
                    tl.atomic_add(dest, 1.0, mask=hit, sem="relaxed")
                    tl.atomic_add(dest + 1, wt, mask=hit, sem="relaxed")
                for t in tl.static_range(2):
                    pos = addr + t * P * K * N
                    neg = pos + 2 * P * K * N
                    iu = pos + (u if flip == 0 else v)[None, :]
                    iv = neg + (v if flip == 0 else u)[None, :]
                    pu = tl.load(POT + iu, hit, 0.0).to(tl.float32)
                    pv = tl.load(POT + iv, hit, 0.0).to(tl.float32)
                    if KIND != 0:
                        iw = pos + (w if flip == 0 else x)[None, :]
                        ix = neg + (x if flip == 0 else w)[None, :]
                        pw = tl.load(POT + iw, hit, 0.0).to(tl.float32)
                        px = tl.load(POT + ix, hit, 0.0).to(tl.float32)
                        A = pu * pw
                        D = pv * px
                    else:
                        A = pu
                        D = pv
                    r = dest + 2 + t * 3
                    if BACK:
                        joint = tl.load(r + 2, hit, 0.0)
                        ga = wt * (tl.load(r, hit, 0.0) + joint * D)
                        gd = wt * (tl.load(r + 1, hit, 0.0) + joint * A)
                        if KIND != 0:
                            tl.atomic_add(GRAD + iw, ga * pu, mask=hit, sem="relaxed")
                            tl.atomic_add(GRAD + ix, gd * pv, mask=hit, sem="relaxed")
                            ga *= pw
                            gd *= px
                        tl.atomic_add(GRAD + iu, ga, mask=hit, sem="relaxed")
                        tl.atomic_add(GRAD + iv, gd, mask=hit, sem="relaxed")
                    else:
                        tl.atomic_add(r, wt * A, mask=hit, sem="relaxed")
                        tl.atomic_add(r + 1, wt * D, mask=hit, sem="relaxed")
                        tl.atomic_add(r + 2, wt * A * D, mask=hit, sem="relaxed")


def _run(pot, ids, query, table, out, grad=None):
    b, _, p, k, n = pot.shape
    one, two, tri = table
    for kind, edge in enumerate((one, one, two)):
        _events[(b * k, triton.cdiv(p, 16))](
            ids,
            one.offsets,
            edge.u,
            edge.v,
            one.mass,
            one.total,
            two.span,
            two.layout,
            two.pairs,
            two.offsets,
            two.prefix,
            tri,
            query,
            pot,
            out,
            grad,
            H,
            E,
            kind,
            k,
            p,
            n,
            16,
            16,
            grad is not None,
            num_warps=1,
        )


class Events(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pot, ids, query, table):
        b, h, p, k, n = pot.shape
        if h != 4 or ids.numel() != b * k or query.shape != (b, p, 4) or pot.numel() >= 2**31:
            raise ValueError("invalid event axes")
        args = pot.contiguous(), ids.contiguous(), query.contiguous()
        out = pot.new_zeros((b, k, p, 3, 8), dtype=torch.float32)
        _run(*args, table, out)
        ctx.save_for_backward(*args)
        ctx.table = table
        return out

    @staticmethod
    def backward(ctx, dy):
        pot, ids, query = ctx.saved_tensors
        grad = torch.zeros_like(pot, dtype=torch.float32)
        _run(pot, ids, query, ctx.table, dy.contiguous(), grad)
        return grad.to(pot.dtype), None, None, None
