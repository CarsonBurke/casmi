"""Price complete three-edge fragments by range search over native neutral masses."""

import torch
import triton
import triton.language as tl

from casmi.inverse.atom_events import E, H, _weight


@triton.jit
def _lower(MASS, start, end, target):
    lo = start + tl.zeros_like(target).to(tl.int32)
    hi = end + tl.zeros_like(target).to(tl.int32)
    while tl.max(hi - lo) > 0:
        m = lo + (hi - lo) // 2
        left = tl.load(MASS + m, lo < hi, 0.0) < target
        lo = tl.where((lo < hi) & left, m + 1, lo)
        hi = tl.where(left, hi, m)
    return lo


@triton.jit
def _sites(BOND, start, code, hit):
    edge = tl.load(BOND + start + (code & 255), hit, 0).to(tl.int32)
    u = edge & 255
    v = (edge >> 8) & 255
    flip = (code & 256) != 0
    return tl.where(flip, v, u), tl.where(flip, u, v)


@triton.jit
def _triad(
    IDS,
    OFF,
    MASS,
    PATH,
    BSTART,
    BOND,
    TOTAL,
    Q,
    POT,
    OUT,
    GRAD,
    HY: tl.constexpr,
    EL: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0)
    graph = tl.load(IDS + row)
    start = tl.load(OFF + graph)
    end = tl.load(OFF + graph + 1)
    if start == end:
        return
    b = row // K
    k = row % K
    total = tl.load(TOTAL + graph)
    bond = tl.load(BSTART + graph)
    p = tl.program_id(1) * B + tl.arange(0, B)
    q = Q + (b * P + p) * 4
    mz = tl.load(q, p < P, 0.0)
    loss = tl.load(q + 1, p < P, 0.0)
    carrier = tl.load(q + 2, p < P, 0.0)
    z = tl.load(q + 3, p < P, 0.0)
    prot = z * HY
    tol = tl.maximum(0.02, (mz + loss) * 50e-6)
    tight = tl.maximum(0.003, (mz + loss) * 10e-6)
    valid = (loss > 0.55) & (tl.abs(z) == 1.0)
    # The product and loss can favor different carrier/transfer hypotheses.
    product = mz + z * EL
    complement = total - loss + carrier
    radius = 9 * HY + tol + 0.001
    low = tl.minimum(product, complement) - tl.maximum(carrier, prot) - radius
    high = tl.maximum(product, complement) - tl.minimum(carrier, prot) + radius
    lo = _lower(MASS, start, end, low)
    hi = _lower(MASS, start, end, high)
    length = tl.max(tl.where(valid, hi - lo, 0))
    addr = (((4 * b * P + p) * K + k) * N)[:, None]
    out = (((b * K + k) * P + p) * 24)[:, None]
    for step in tl.range(0, length, T):
        j = lo[:, None] + step + tl.arange(0, T)[None, :]
        ok = (j < hi[:, None]) & valid[:, None]
        a = tl.load(MASS + j, ok, 0.0)
        dp = product[:, None] - a
        dl = loss[:, None] - (total - a)
        wt = tl.maximum(
            _weight(dp - carrier[:, None], dl, tol[:, None], tight[:, None], 9, HY),
            _weight(
                dp - prot[:, None], dl - carrier[:, None] + prot[:, None], tol[:, None], tight[:, None], 9, HY
            ),
        )
        hit = ok & (wt > 0.0)
        if tl.max(hit.to(tl.int32)) != 0:
            path = tl.load(PATH + j, hit, 0).to(tl.int32)
            u, v = _sites(BOND, bond, path, hit)
            w, x = _sites(BOND, bond, path >> 9, hit)
            y, zl = _sites(BOND, bond, path >> 18, hit)
            dest = OUT + out + (((path >> 27) & 3) - 1) * 8
            if not BACK:
                tl.atomic_add(dest, 1.0, mask=hit, sem="relaxed")
                tl.atomic_add(dest + 1, wt, mask=hit, sem="relaxed")
            for t in tl.static_range(2):
                pos = addr + t * P * K * N
                neg = pos + 2 * P * K * N
                pu = tl.load(POT + pos + u, hit, 0.0).to(tl.float32)
                pw = tl.load(POT + pos + w, hit, 0.0).to(tl.float32)
                py = tl.load(POT + pos + y, hit, 0.0).to(tl.float32)
                pv = tl.load(POT + neg + v, hit, 0.0).to(tl.float32)
                px = tl.load(POT + neg + x, hit, 0.0).to(tl.float32)
                pz = tl.load(POT + neg + zl, hit, 0.0).to(tl.float32)
                A = pu * pw * py
                D = pv * px * pz
                r = dest + 2 + t * 3
                if BACK:
                    joint = tl.load(r + 2, hit, 0.0)
                    ga = wt * (tl.load(r, hit, 0.0) + joint * D)
                    gd = wt * (tl.load(r + 1, hit, 0.0) + joint * A)
                    tl.atomic_add(GRAD + pos + u, ga * pw * py, mask=hit, sem="relaxed")
                    tl.atomic_add(GRAD + pos + w, ga * pu * py, mask=hit, sem="relaxed")
                    tl.atomic_add(GRAD + pos + y, ga * pu * pw, mask=hit, sem="relaxed")
                    tl.atomic_add(GRAD + neg + v, gd * px * pz, mask=hit, sem="relaxed")
                    tl.atomic_add(GRAD + neg + x, gd * pv * pz, mask=hit, sem="relaxed")
                    tl.atomic_add(GRAD + neg + zl, gd * pv * px, mask=hit, sem="relaxed")
                else:
                    tl.atomic_add(r, wt * A, mask=hit, sem="relaxed")
                    tl.atomic_add(r + 1, wt * D, mask=hit, sem="relaxed")
                    tl.atomic_add(r + 2, wt * A * D, mask=hit, sem="relaxed")


def _run(pot, ids, query, table, out, grad=None):
    b, _, p, k, n = pot.shape
    three, graph, total = table
    _triad[(b * k, triton.cdiv(p, 16))](
        ids,
        three.offsets,
        three.mass,
        three.path,
        graph.bond_off,
        graph.bond,
        total,
        query,
        pot,
        out,
        grad,
        H,
        E,
        k,
        p,
        n,
        16,
        8,
        grad is not None,
        num_warps=1,
    )


class Triad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pot, ids, query, table):
        b, h, p, k, n = pot.shape
        if h != 4 or ids.numel() != b * k or query.shape != (b, p, 4) or pot.numel() >= 2**31:
            raise ValueError("invalid reaction axes")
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
